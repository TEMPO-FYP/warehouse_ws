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

"""TEMPO shared multi-robot controller node using Nav2, native MoveIt 2, and TF2."""

from dataclasses import dataclass, field
import json
import math
import os
import queue
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, Twist, TwistStamped
from gz.msgs10.empty_pb2 import Empty as GzEmpty  # type: ignore[import-not-found]
from gz.msgs10.stringmsg_pb2 import StringMsg as GzStringMsg  # type: ignore[import-not-found]
from gz.transport13 import Node as GzNode  # type: ignore[import-not-found]
from nav2_msgs.action import NavigateToPose
from nav2_msgs.srv import ClearEntireCostmap
import rclpy
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from robot_controllers.geometry_utils import (
    quaternion_to_yaw,
    rpy_to_quat_tuple,
    transform_base_to_world,
    transform_world_to_base,
    yaw_to_quaternion,
    z_approach_quat_tuple,
)
from robot_controllers.map_standoff import OccupancyMap
from robot_controllers.moveit_client import MoveItRobotClient
from robot_controllers.planning_scene_manager import PlanningSceneManager
from robot_controllers.ramp_transit import (
    ACCEL_MPS2,
    BLOCKED_WAIT_S,
    heading,
    MAX_CROSS_TRACK_M,
    merge_collinear,
    needs_turn,
    plan_transit,
    RAMP_WAIT_TIMEOUT_S,
    RampGate,
    robot_in_way,
    segment_command,
    segment_timeout_s,
    Transit,
    turn_command,
)
from robot_controllers.sdf_scene_loader import (
    build_world_collision_objects,
    parse_world_sdf_includes,
    WorldIncludeMap,
)
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
import tf2_ros
from warehouse_sim.nav_layers import NavLayers
import yaml


PoseEntry = Tuple[float, float, float, Tuple[float, float, float, float]]
Point2 = Tuple[float, float]


class _RampAbort(Exception):
    """Raised inside a ramp control step to stop the ramp motion."""


def _is_in_cargo_bumper_cone(
    cargo_pose: PoseEntry,
    robot_pose: PoseEntry,
    cone_cos: float = 0.707,
) -> bool:
    """Return True if `robot_pose` sits inside the ±45 deg front/rear bumper cone."""
    dx = robot_pose[0] - cargo_pose[0]
    dy = robot_pose[1] - cargo_pose[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-4:
        return False
    cargo_yaw = quaternion_to_yaw(*cargo_pose[3])
    proj = abs(dx * math.cos(cargo_yaw) + dy * math.sin(cargo_yaw))
    return (proj / dist) > cone_cos


@dataclass
class RobotProfile:
    """Resolved per-instance configuration loaded from `controller_config.yaml`."""

    instance_id: str
    profile_name: str
    namespace: str
    gazebo_model_name: str
    base_frame: str
    tcp_frame: str
    standoff_distance: float
    manipulation_standoff: float
    nav_timeout_sec: float
    robot_clearance_radius: float
    fine_align_pulses: bool
    min_pulse_duration_sec: float
    move_group_name: str
    gripper_mode: str
    gripper_group_name: str
    gripper_action_name: Optional[str]
    gripper_open_position: float
    gripper_closed_position: float
    gripper_max_effort: float
    gripper_open_tolerance: float
    gripper_closed_tolerance: float
    arm_joint_tolerance: float
    moveit_timeout_sec: float
    min_reach_m: float
    max_reach_m: float
    place_drop_standoff: float
    place_clear_z_offset: float
    use_kinematic_attach: bool
    attach_max_distance_m: float
    default_object_dims: Tuple[float, float, float]
    grasp_roll_rad: float
    grasp_pitch_rad: float
    grasp_lateral_offset_m: float
    srdf_states: Dict[str, str] = field(default_factory=dict)
    touch_links: List[str] = field(default_factory=list)
    supports_manipulation: bool = True
    supports_navigation: bool = True
    tcp_approach_axis: str = 'x'
    cargo_surface_z_offset: float = 0.110
    joint_states_topic: Optional[str] = None
    use_namespaced_tf: bool = False
    cmd_vel_stamped: bool = False
    gripper_attach_position: Optional[float] = None


def _build_profile(instance_id: str, profile_name: str, raw: Dict[str, Any]) -> RobotProfile:
    nav = raw.get('navigation', {})
    manip = raw.get('manipulation', {})
    raw_dims = manip.get('default_object_dims', [0.06, 0.06, 0.06])
    raw_js_topic = raw.get('joint_states_topic')
    raw_attach_pos = manip.get('gripper_attach_position')
    return RobotProfile(
        instance_id=instance_id,
        profile_name=profile_name,
        namespace=str(raw.get('namespace', '')).strip().rstrip('/'),
        gazebo_model_name=str(raw.get('gazebo_model_name', instance_id)),
        base_frame=str(raw.get('base_frame', 'base_link')),
        tcp_frame=str(raw.get('tcp_frame', 'gripper_tcp')),
        standoff_distance=float(nav.get('standoff_distance', 0.90)),
        manipulation_standoff=float(nav.get('manipulation_standoff', 0.73)),
        nav_timeout_sec=float(nav.get('nav_timeout_sec', 150.0)),
        robot_clearance_radius=float(nav.get('robot_clearance_radius', 0.36)),
        fine_align_pulses=bool(nav.get('fine_align_pulses', False)),
        min_pulse_duration_sec=float(nav.get('min_pulse_duration_sec', 0.55)),
        move_group_name=str(manip.get('move_group_name', 'z1_arm')),
        gripper_mode=str(manip.get('gripper_mode', 'move_group')),
        gripper_group_name=str(manip.get('gripper_group_name', 'z1_gripper')),
        gripper_action_name=manip.get('gripper_action_name'),
        gripper_open_position=float(manip.get('gripper_open_position', -1.50)),
        gripper_closed_position=float(manip.get('gripper_closed_position', 0.0)),
        gripper_max_effort=float(manip.get('gripper_max_effort', 50.0)),
        gripper_open_tolerance=float(manip.get('gripper_open_tolerance', 0.08)),
        gripper_closed_tolerance=float(manip.get('gripper_closed_tolerance', 0.02)),
        arm_joint_tolerance=float(manip.get('arm_joint_tolerance', 0.005)),
        moveit_timeout_sec=float(manip.get('moveit_timeout_sec', 45.0)),
        min_reach_m=float(manip.get('min_reach_m', 0.40)),
        max_reach_m=float(manip.get('max_reach_m', 0.85)),
        place_drop_standoff=float(manip.get('place_drop_standoff', 0.72)),
        place_clear_z_offset=float(manip.get('place_clear_z_offset', 0.055)),
        use_kinematic_attach=bool(manip.get('use_kinematic_attach', False)),
        attach_max_distance_m=float(manip.get('attach_max_distance_m', 0.18)),
        default_object_dims=(float(raw_dims[0]), float(raw_dims[1]), float(raw_dims[2])),
        grasp_roll_rad=float(
            manip.get('grasp_roll_rad', math.pi / 2.0 if profile_name == 'b1z1' else 0.0)
        ),
        grasp_pitch_rad=float(
            manip.get('grasp_pitch_rad', 0.26 if profile_name == 'b1z1' else 0.0)
        ),
        grasp_lateral_offset_m=float(
            manip.get('grasp_lateral_offset_m', 0.028 if profile_name == 'b1z1' else 0.0)
        ),
        srdf_states=dict(manip.get('srdf_states', {})),
        touch_links=list(manip.get('touch_links', [])),
        supports_manipulation=bool(raw.get('supports_manipulation', True)),
        supports_navigation=bool(raw.get('supports_navigation', True)),
        tcp_approach_axis=str(manip.get('tcp_approach_axis', 'x')).strip().lower(),
        cargo_surface_z_offset=float(raw.get('cargo_surface_z_offset', 0.110)),
        joint_states_topic=str(raw_js_topic).strip() if raw_js_topic else None,
        use_namespaced_tf=bool(raw.get('use_namespaced_tf', False)),
        cmd_vel_stamped=bool(raw.get('cmd_vel_stamped', False)),
        gripper_attach_position=(
            float(raw_attach_pos) if raw_attach_pos is not None else None
        ),
    )


def _load_config() -> Dict[str, Any]:
    pkg_dir = get_package_share_directory('robot_controllers')
    config_path = os.path.join(pkg_dir, 'config', 'controller_config.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


class MobileRobotController(Node):
    """Execute TEMPO mobile_robot subtasks across configured robot profiles via Nav2 & MoveIt 2."""

    def __init__(self) -> None:
        """Initialise per-robot clients, TF2 listener, pose bridge, and occupancy map."""
        super().__init__(
            'mobile_robot_controller',
            parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)],
        )

        config = _load_config()
        world_cfg = config.get('world', {})
        self._world_name: str = str(world_cfg.get('name', 'default'))
        self._fixture_surface_z: Dict[str, float] = {
            k: float(v) for k, v in world_cfg.get('fixture_surface_z', {}).items()
        }
        self._fixture_dims: Dict[str, Tuple[float, float, float]] = {
            k: (float(v[0]), float(v[1]), float(v[2]))
            for k, v in world_cfg.get('fixture_dims', {}).items()
        }
        self._fixture_drop_dims: Dict[str, Tuple[float, float]] = {
            k: (float(v[0]), float(v[1]))
            for k, v in world_cfg.get('fixture_drop_dims', {}).items()
        }
        # Drivable levels (ground, mezzanine): fixture_surface_z / fixture_dims heights are
        # measured from the floor the fixture stands on, not from z = 0.
        try:
            self._nav_layers: Optional[NavLayers] = NavLayers.load_default()
        except Exception as exc:
            self.get_logger().warn(f'[init] Could not load navigation layers: {exc}')
            self._nav_layers = None
        self._occ_map = self._load_occupancy_map(
            str(world_cfg.get('map_package', 'warehouse_sim')),
            str(world_cfg.get('map_yaml_relpath', 'maps/warehouse_map.yaml')),
        )
        self._world_includes: WorldIncludeMap = {}
        try:
            sim_share = get_package_share_directory(
                str(world_cfg.get('map_package', 'warehouse_sim'))
            )
            world_sdf_path = os.path.join(sim_share, 'worlds', f'{self._world_name}.sdf')
            if not os.path.isfile(world_sdf_path):
                world_sdf_path = os.path.join(sim_share, 'worlds', 'warehouse.sdf')
            self._world_includes = parse_world_sdf_includes(world_sdf_path)
        except Exception:
            self._world_includes = {}

        raw_profiles = config.get('robot_profiles', {})
        raw_instances = config.get('robot_instances', {})
        self._profiles: Dict[str, RobotProfile] = {}
        self._managed_prefixes = set(raw_profiles.keys())
        for instance_id, profile_name in raw_instances.items():
            if profile_name not in raw_profiles:
                raise KeyError(
                    f"Robot instance '{instance_id}' references unknown profile '{profile_name}'."
                )
            self._profiles[instance_id] = _build_profile(
                instance_id, profile_name, raw_profiles[profile_name]
            )
            self._managed_prefixes.add(instance_id.rsplit('_', 1)[0])

        self._cb_group = ReentrantCallbackGroup()
        self._pose_lock = threading.Lock()
        self._pose_registry: Dict[str, PoseEntry] = {}
        self._js_lock = threading.Lock()
        self._joint_positions: Dict[str, Dict[str, float]] = {
            inst: {} for inst in self._profiles
        }
        self._attach_lock = threading.Lock()
        self._attached_objects: Dict[str, Optional[str]] = {
            inst: None for inst in self._profiles
        }
        self._nav_goal_lock = threading.Lock()
        self._blocked_goals: Dict[str, List[Tuple[float, float, float]]] = {}
        self._active_nav_goals: Dict[str, Tuple[float, float]] = {}
        # Where forward fine-align pulses started (pulses bypass Nav2's costmap).
        self._pulse_origin: Dict[str, Tuple[float, float]] = {}
        # Robots running (or about to run) a subtask; others are idle and may be
        # asked to park at their start pose when they block a pick/place spot.
        self._busy_robots: Set[str] = set()
        self._home_poses: Dict[str, Tuple[float, float, float]] = {}
        self._clearing_robots: Set[str] = set()
        self._stop_event = threading.Event()
        self._robot_queues: Dict[str, queue.Queue] = {
            inst: queue.Queue() for inst in self._profiles
        }
        self._worker_threads: Dict[str, threading.Thread] = {}

        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)
        self._robot_tf_buffers: Dict[str, tf2_ros.Buffer] = {}

        any_attach = any(p.use_kinematic_attach for p in self._profiles.values())
        self._gz_node: Optional[GzNode] = GzNode() if any_attach else None

        self.create_subscription(
            String, '/mission/subtask', self._subtask_callback, 10, callback_group=self._cb_group
        )
        self.create_subscription(
            TFMessage,
            f'/world/{self._world_name}/pose/info',
            self._pose_callback,
            10,
            callback_group=self._cb_group,
        )
        self._feedback_pub = self.create_publisher(String, '/mission/feedback', 10)

        self._nav_clients: Dict[str, ActionClient] = {}
        self._clear_costmap_clients: Dict[str, List[Any]] = {}
        # One controller node drives every robot, so an in-process lock keeps the ramp
        # to one robot at a time (see ramp_transit.RampGate).
        self._ramp_gate = RampGate()
        self._moveit_clients: Dict[str, MoveItRobotClient] = {}
        self._scene_managers: Dict[str, PlanningSceneManager] = {}
        self._cmd_vel_pubs: Dict[str, Any] = {}
        self._gz_attach_pubs: Dict[str, Any] = {}
        self._gz_detach_pubs: Dict[str, Any] = {}

        tf_static_qos = QoSProfile(
            depth=100,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )

        for inst, prof in self._profiles.items():
            ns_prefix = f'/{prof.namespace.strip("/")}' if prof.namespace.strip('/') else ''
            nav_topic = f'{ns_prefix}/navigate_to_pose'
            js_topic = prof.joint_states_topic or f'{ns_prefix}/joint_states'
            cmd_topic = f'{ns_prefix}/cmd_vel'

            if prof.use_namespaced_tf and ns_prefix:
                buf = tf2_ros.Buffer()
                self._robot_tf_buffers[inst] = buf
                self.create_subscription(
                    TFMessage,
                    f'{ns_prefix}/tf',
                    lambda msg, b=buf: self._ingest_tf(b, msg, static=False),
                    100,
                    callback_group=self._cb_group,
                )
                self.create_subscription(
                    TFMessage,
                    f'{ns_prefix}/tf_static',
                    lambda msg, b=buf: self._ingest_tf(b, msg, static=True),
                    tf_static_qos,
                    callback_group=self._cb_group,
                )

            if prof.supports_navigation:
                self._nav_clients[inst] = ActionClient(
                    self, NavigateToPose, nav_topic, callback_group=self._cb_group
                )
                vel_msg_type = TwistStamped if prof.cmd_vel_stamped else Twist
                self._cmd_vel_pubs[inst] = self.create_publisher(vel_msg_type, cmd_topic, 10)
                self._clear_costmap_clients[inst] = [
                    self.create_client(
                        ClearEntireCostmap,
                        f'{ns_prefix}/{costmap}/clear_entirely_{costmap}',
                        callback_group=self._cb_group,
                    )
                    for costmap in ('local_costmap', 'global_costmap')
                ]
            if prof.supports_manipulation:
                self._moveit_clients[inst] = MoveItRobotClient(
                    self,
                    namespace=ns_prefix,
                    wait_future_fn=self._wait_future,
                    callback_group=self._cb_group,
                    moveit_timeout_sec=prof.moveit_timeout_sec,
                    gripper_action_name=(
                        prof.gripper_action_name
                        if prof.gripper_mode == 'gripper_command' else None
                    ),
                )
                self._scene_managers[inst] = PlanningSceneManager(
                    self,
                    spin_locally=False,
                    namespace=ns_prefix,
                    touch_links=prof.touch_links or None,
                )
                if prof.use_kinematic_attach and self._gz_node is not None:
                    self._gz_attach_pubs[inst] = self._gz_node.advertise(
                        f'{ns_prefix}/attach', GzStringMsg
                    )
                    self._gz_detach_pubs[inst] = self._gz_node.advertise(
                        f'{ns_prefix}/detach', GzEmpty
                    )
                self.create_subscription(
                    JointState,
                    js_topic,
                    lambda msg, robot_id=inst: self._joint_state_callback(robot_id, msg),
                    1,
                    callback_group=self._cb_group,
                )
                nav_desc = f'nav={nav_topic}' if prof.supports_navigation else 'nav=disabled'
                self.get_logger().info(
                    f'[init] {inst} (profile={prof.profile_name}): {nav_desc}, '
                    f'moveit={ns_prefix}/move_action, tcp={prof.tcp_frame}'
                )
            else:
                self.get_logger().info(
                    f'[init] {inst} (profile={prof.profile_name}): nav={nav_topic} (nav-only)'
                )
            worker = threading.Thread(
                target=self._robot_worker_loop,
                args=(inst,),
                name=f'{inst}_worker',
                daemon=True,
            )
            worker.start()
            self._worker_threads[inst] = worker

    def destroy_node(self) -> bool:
        """Stop per-robot worker threads cleanly before destroying the ROS node."""
        self._stop_event.set()
        for q in self._robot_queues.values():
            q.put(None)
        for worker in self._worker_threads.values():
            worker.join(timeout=1.0)
        return super().destroy_node()

    def _gz_attach(self, robot: str, object_name: str) -> bool:
        """Publish to Gazebo DynamicAttachSystem to weld `object_name` rigidly to the gripper."""
        pub = self._gz_attach_pubs.get(robot)
        if pub is None:
            return False
        msg = GzStringMsg()
        msg.data = object_name
        ok = bool(pub.publish(msg))
        time.sleep(0.05)
        ok = bool(pub.publish(msg)) or ok
        self._sim_sleep(0.15)
        return ok

    def _gz_detach(self, robot: str) -> bool:
        """Publish to Gazebo DynamicAttachSystem to remove the rigid grasp joint."""
        pub = self._gz_detach_pubs.get(robot)
        if pub is None:
            return False
        msg = GzEmpty()
        ok = bool(pub.publish(msg))
        time.sleep(0.05)
        ok = bool(pub.publish(msg)) or ok
        self._sim_sleep(0.25)
        return ok

    # Fixtures whose footprint is larger than this are approached with the regular
    # `standoff_distance` measured from their centre (not the small-object
    # `manipulation_standoff` capped by arm reach), e.g. a 5 m conveyor belt.
    _LARGE_FIXTURE_MIN_SIZE_M = 0.40
    _DROP_SURFACE_EDGE_MARGIN_M = 0.06
    _WIDE_FIXTURE_MIN_LEN_M = 1.50
    _WIDE_ANCHOR_TIP_MARGIN_M = 0.30
    _WIDE_ANCHOR_OFFSETS_M = (0.0, 0.9, -0.9, 1.5, -1.5, 2.0, -2.0)
    _ROBOT_SEPARATION_MARGIN_M = 0.25
    # Alignment goals: give up on a goal when the robot stops getting closer,
    # mark it blocked and try the next best standoff (e.g. the other side of a fixture).
    _NAV_PROGRESS_WINDOW_S = 20.0
    _NAV_PROGRESS_MIN_M = 0.3
    _ALIGN_GOAL_ATTEMPTS = 3
    _BLOCKED_GOAL_RADIUS_M = 0.6
    # Extra clearance for goals at small targets (pedestals): Nav2 goal tolerance
    # (0.25 m) + 0.10 m, so the robot can turn in place wherever it stops.
    _TURN_SAFE_MARGIN_M = 0.35

    def _is_large_fixture(self, entity_name: str) -> bool:
        if any(
            entity_name.startswith(p)
            for p in ('Packing_Station', 'Picking_Shelves', 'Pallet_Standard')
        ):
            return True
        dims = next(
            (d for prefix, d in self._fixture_dims.items() if entity_name.startswith(prefix)),
            None,
        )
        return dims is not None and max(dims[0], dims[1]) > self._LARGE_FIXTURE_MIN_SIZE_M

    def _fixture_drop_footprint(self, entity_name: str) -> Optional[Tuple[float, float]]:
        """Return usable `(length_x, width_y)` top-surface bounds for placing onto a fixture."""
        drop = next(
            (
                d for prefix, d in self._fixture_drop_dims.items()
                if entity_name.startswith(prefix)
            ),
            None,
        )
        if drop is not None:
            return drop
        dims = next(
            (d for prefix, d in self._fixture_dims.items() if entity_name.startswith(prefix)),
            None,
        )
        if dims is None:
            return None
        inset = 2.0 * self._DROP_SURFACE_EDGE_MARGIN_M
        return (max(0.0, dims[0] - inset), max(0.0, dims[1] - inset))

    def _clamp_drop_to_fixture_surface(
        self,
        location_name: str,
        cand_wx: float,
        cand_wy: float,
        fixture_pose: PoseEntry,
    ) -> Tuple[float, float]:
        """Clamp a world XY drop candidate inside the fixture's safe top-surface footprint."""
        footprint = self._fixture_drop_footprint(location_name)
        if footprint is None:
            return cand_wx, cand_wy
        fpos = fixture_pose[:3]
        fquat = fixture_pose[3]
        loc_x, loc_y, _ = transform_world_to_base(cand_wx, cand_wy, fpos[2], fpos, fquat)
        hx = 0.5 * footprint[0]
        hy = 0.5 * footprint[1]
        clamped_x = max(-hx, min(hx, loc_x))
        clamped_y = max(-hy, min(hy, loc_y))
        wx, wy, _ = transform_base_to_world(clamped_x, clamped_y, 0.0, fpos, fquat)
        return wx, wy

    _PULSE_ROBOT_MARGIN_M = 0.10

    def _pulse_hits_robot(self, robot: str, vx: float, vy: float, dur: float) -> bool:
        """Return True if a fine-align pulse would end too close to another robot."""
        pose = self._get_robot_pose(robot)
        if pose is None or (vx == 0.0 and vy == 0.0):
            return False
        x, y, _, q = pose
        yaw = math.atan2(2.0 * (q[3] * q[2] + q[0] * q[1]), 1.0 - 2.0 * (q[1] ** 2 + q[2] ** 2))
        nx = x + (vx * math.cos(yaw) - vy * math.sin(yaw)) * dur
        ny = y + (vx * math.sin(yaw) + vy * math.cos(yaw)) * dur
        prof = self._profiles[robot]
        for other_id, other_prof in self._profiles.items():
            if other_id == robot:
                continue
            other = self._get_robot_pose(other_id)
            if other is None:
                continue
            limit = (prof.robot_clearance_radius + other_prof.robot_clearance_radius
                     + self._PULSE_ROBOT_MARGIN_M)
            before = math.hypot(x - other[0], y - other[1])
            after = math.hypot(nx - other[0], ny - other[1])
            if after < limit and after < before:
                return True
        return False

    def _build_forbidden_zones(self, robot: str) -> List[Tuple[float, float, float]]:
        """Return `(x, y, min_sep)` exclusion zones for other robots and active goals."""
        prof = self._profiles[robot]
        zones: List[Tuple[float, float, float]] = []
        for other_id, other_prof in self._profiles.items():
            if other_id == robot:
                continue
            min_sep = (
                prof.robot_clearance_radius
                + other_prof.robot_clearance_radius
                + self._ROBOT_SEPARATION_MARGIN_M
            )
            reserved = self._active_nav_goals.get(other_id)
            if reserved is not None:
                zones.append((reserved[0], reserved[1], min_sep))
            other_pose = self._get_robot_pose(other_id)
            if other_pose is not None:
                zones.append((other_pose[0], other_pose[1], min_sep))
        zones.extend(self._blocked_goals.get(robot, []))
        return zones

    def _fixture_nav_anchors(
        self,
        location_name: Optional[str],
        fixture_pose: Optional[PoseEntry],
        fallback_xy: Tuple[float, float],
    ) -> List[Tuple[float, float]]:
        """Generate standoff anchor XY points distributed along a wide fixture."""
        if not location_name or fixture_pose is None:
            return [fallback_xy]
        drop = self._fixture_drop_footprint(location_name)
        if drop is None or max(drop) < self._WIDE_FIXTURE_MIN_LEN_M:
            return [(float(fixture_pose[0]), float(fixture_pose[1]))]

        long_is_x = drop[0] >= drop[1]
        half_long = max(0.0, 0.5 * max(drop) - self._WIDE_ANCHOR_TIP_MARGIN_M)
        anchors: List[Tuple[float, float]] = []
        if math.hypot(fallback_xy[0] - fixture_pose[0], fallback_xy[1] - fixture_pose[1]) > 0.05:
            anchors.append(fallback_xy)

        seen_offsets: List[float] = []
        for raw_off in self._WIDE_ANCHOR_OFFSETS_M:
            off = max(-half_long, min(half_long, raw_off))
            if any(abs(off - prev) < 1e-4 for prev in seen_offsets):
                continue
            seen_offsets.append(off)
            lx, ly = (off, 0.0) if long_is_x else (0.0, off)
            wx, wy, _ = transform_base_to_world(
                lx, ly, 0.0, fixture_pose[:3], fixture_pose[3]
            )
            anchors.append((wx, wy))
        return anchors

    def _resolve_place_anchor(
        self,
        location: str,
        fixture_pose: PoseEntry,
        robot_pose: Optional[PoseEntry],
    ) -> Tuple[float, float]:
        """Project wide-fixture place anchor onto the section facing `robot_pose`."""
        drop = self._fixture_drop_footprint(location)
        if robot_pose is None or drop is None or max(drop) < self._WIDE_FIXTURE_MIN_LEN_M:
            return float(fixture_pose[0]), float(fixture_pose[1])
        half_long = max(0.0, 0.5 * max(drop) - self._WIDE_ANCHOR_TIP_MARGIN_M)
        loc_x, loc_y, _ = transform_world_to_base(
            robot_pose[0], robot_pose[1], fixture_pose[2],
            fixture_pose[:3], fixture_pose[3],
        )
        if drop[0] >= drop[1]:
            ax, ay = max(-half_long, min(half_long, loc_x)), 0.0
        else:
            ax, ay = 0.0, max(-half_long, min(half_long, loc_y))
        wx, wy, _ = transform_base_to_world(ax, ay, 0.0, fixture_pose[:3], fixture_pose[3])
        return wx, wy

    _SUPPORT_XY_MARGIN_M = 0.05
    _SUPPORT_Z_BELOW_M = 0.10
    _SUPPORT_Z_ABOVE_M = 0.35

    def _support_fixture_of(
        self, wx: float, wy: float, wz: float
    ) -> Optional[Tuple[str, PoseEntry]]:
        """
        Return the large fixture an object at (wx, wy, wz) rests on, if any.

        The object must lie inside the fixture's footprint and just above its
        top surface (e.g. a block on the conveyor belt).
        """
        with self._pose_lock:
            snapshot = dict(self._pose_registry)
        best: Optional[Tuple[float, str, PoseEntry]] = None
        for name, pose in snapshot.items():
            if not self._is_large_fixture(name):
                continue
            dims = next(
                (d for prefix, d in self._fixture_dims.items() if name.startswith(prefix)),
                None,
            )
            if dims is None:
                continue
            lx, ly, _ = transform_world_to_base(wx, wy, pose[2], pose[:3], pose[3])
            if (abs(lx) > 0.5 * dims[0] + self._SUPPORT_XY_MARGIN_M
                    or abs(ly) > 0.5 * dims[1] + self._SUPPORT_XY_MARGIN_M):
                continue
            surface_z = self._infer_surface_z(name, pose)
            if not (surface_z - self._SUPPORT_Z_BELOW_M <= wz
                    <= surface_z + self._SUPPORT_Z_ABOVE_M):
                continue
            score = abs(wz - surface_z)
            if best is None or score < best[0]:
                best = (score, name, pose)
        return (best[1], best[2]) if best is not None else None

    def _fixture_side_angles(
        self,
        name: str,
        fixture_pose: PoseEntry,
        robot_pose: Optional[PoseEntry],
    ) -> List[float]:
        """
        Approach directions square to a fixture's long side, robot's side first.

        Each angle points from the fixture toward a standoff (the convention of
        ``preferred_approach_angles``).
        """
        dims = next(
            (d for prefix, d in self._fixture_dims.items() if name.startswith(prefix)),
            None,
        )
        fyaw = quaternion_to_yaw(*fixture_pose[3])
        long_is_x = dims is None or dims[0] >= dims[1]
        normal = fyaw + math.pi / 2.0 if long_is_x else fyaw
        sides = [normal, normal + math.pi]
        if robot_pose is not None:
            dx, dy = robot_pose[0] - fixture_pose[0], robot_pose[1] - fixture_pose[1]
            sides.sort(key=lambda a: -(dx * math.cos(a) + dy * math.sin(a)))
        return [math.atan2(math.sin(a), math.cos(a)) for a in sides]

    @staticmethod
    def _ingest_tf(buf: tf2_ros.Buffer, msg: TFMessage, static: bool) -> None:
        setter = buf.set_transform_static if static else buf.set_transform
        authority = 'ns_tf_static' if static else 'ns_tf'
        for tf in msg.transforms:
            setter(tf, authority)

    def _lookup_frame_in_map(
        self, frame_id: str, robot: Optional[str] = None
    ) -> Optional[PoseEntry]:
        """Look up `frame_id` in world `map` coordinates via TF2."""
        buf = self._robot_tf_buffers.get(robot, self._tf_buffer) if robot else self._tf_buffer
        try:
            tf = buf.lookup_transform(
                'map', frame_id, rclpy.time.Time(), timeout=Duration(seconds=0.5)
            )
        except Exception:
            return None
        tr = tf.transform.translation
        rot = tf.transform.rotation
        return (float(tr.x), float(tr.y), float(tr.z), (rot.x, rot.y, rot.z, rot.w))

    def _get_tcp_world_pose(
        self,
        robot: str,
        offset_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> Optional[PoseEntry]:
        """Return world `(x, y, z, quat)` of `robot`'s `tcp_frame` + local `offset_xyz`."""
        prof = self._profiles[robot]
        tcp_pose = self._lookup_frame_in_map(prof.tcp_frame, robot=robot)
        if tcp_pose is None:
            return None
        px, py, pz, quat = tcp_pose
        wx, wy, wz = transform_base_to_world(
            offset_xyz[0], offset_xyz[1], offset_xyz[2], (px, py, pz), quat
        )
        return (wx, wy, wz, quat)

    def _confirm_object_z(
        self,
        robot: str,
        object_name: str,
        min_z: float,
        timeout_sec: float = 3.0,
    ) -> Optional[float]:
        """Wait until the bridged Gazebo pose of `object_name` reaches `min_z`."""
        deadline = time.monotonic() + timeout_sec
        z_val: Optional[float] = None
        while True:
            pose = self._resolve_target_pose(object_name)
            z_val = pose[2] if pose is not None else None
            if z_val is not None and z_val >= min_z:
                return z_val
            if time.monotonic() >= deadline:
                return z_val
            time.sleep(0.2)

    def _load_occupancy_map(self, pkg_name: str, rel_path: str) -> Optional[OccupancyMap]:
        try:
            map_yaml = os.path.join(get_package_share_directory(pkg_name), rel_path)
            if os.path.isfile(map_yaml):
                self.get_logger().info(f'[init] Loaded standoff map from {map_yaml}')
                return OccupancyMap(map_yaml)
        except Exception as exc:
            self.get_logger().warn(f'[init] Could not load static standoff map: {exc}')
        return None

    def _pose_callback(self, msg: TFMessage) -> None:
        with self._pose_lock:
            for transform in msg.transforms:
                name = transform.child_frame_id
                if not name:
                    continue
                tr = transform.transform.translation
                rot = transform.transform.rotation
                self._pose_registry[name] = (tr.x, tr.y, tr.z, (rot.x, rot.y, rot.z, rot.w))

    def _joint_state_callback(self, robot: str, msg: JointState) -> None:
        with self._js_lock:
            table = self._joint_positions[robot]
            for name, pos in zip(msg.name, msg.position):
                table[name] = float(pos)

    def _get_joint_positions(self, robot: str) -> Dict[str, float]:
        with self._js_lock:
            return dict(self._joint_positions.get(robot, {}))

    def _sim_sleep(self, sim_sec: float) -> None:
        if sim_sec <= 0.0:
            return
        start_ns = self.get_clock().now().nanoseconds
        if start_ns <= 0:
            time.sleep(sim_sec)
            return
        target_ns = start_ns + int(sim_sec * 1e9)
        wall_deadline = time.monotonic() + max(15.0, sim_sec * 18.0)
        while self.get_clock().now().nanoseconds < target_ns and time.monotonic() < wall_deadline:
            time.sleep(0.05)

    def _get_robot_pose(self, robot: str) -> Optional[PoseEntry]:
        prof = self._profiles[robot]
        if not prof.supports_navigation:
            tf_pose = self._lookup_frame_in_map(prof.base_frame, robot=robot)
            if tf_pose is not None:
                return tf_pose
        with self._pose_lock:
            return (
                self._pose_registry.get(prof.gazebo_model_name)
                or self._pose_registry.get(f'{prof.gazebo_model_name}::base_link')
            )

    def _resolve_target_pose(self, entity_name: str) -> Optional[PoseEntry]:
        """Resolve a physical Gazebo entity pose from `/world/<world>/pose/info`."""
        alias = (
            self._profiles[entity_name].gazebo_model_name
            if entity_name in self._profiles
            else None
        )
        deadline = time.monotonic() + 1.5
        while True:
            with self._pose_lock:
                entry = self._pose_registry.get(entity_name)
                if entry is None and alias:
                    entry = self._pose_registry.get(alias)
            if entry is not None:
                return entry
            if time.monotonic() >= deadline:
                break
            time.sleep(0.1)

        with self._pose_lock:
            sample = sorted(self._pose_registry.keys())[:10]
        self.get_logger().error(
            f"[pose] '{entity_name}' not found in /world/{self._world_name}/pose/info. "
            f'Sample entities: {sample}'
        )
        return None

    def _wait_future(self, future: Any, timeout_sec: float) -> bool:
        done = threading.Event()
        future.add_done_callback(lambda _: done.set())
        start_ns = self.get_clock().now().nanoseconds
        if start_ns <= 0:
            return done.wait(timeout=timeout_sec)
        target_ns = start_ns + int(timeout_sec * 1e9)
        wall_deadline = time.monotonic() + max(30.0, timeout_sec * 10.0)
        while time.monotonic() < wall_deadline:
            if done.wait(timeout=0.05):
                return True
            if self.get_clock().now().nanoseconds >= target_ns:
                break
        return done.is_set()

    def _subtask_callback(self, msg: String) -> None:
        try:
            subtask = json.loads(msg.data.strip())
        except Exception as exc:
            self.get_logger().error(f'[subtask] Unhandled exception: {exc}')
            return

        plan_id = subtask.get('plan_id', '')
        task_id = subtask.get('task_id', '')
        robot = subtask.get('robot', '')
        skills = subtask.get('required_skills', [])

        if robot not in self._profiles and not any(
            robot.startswith(prefix) for prefix in self._managed_prefixes
        ):
            return

        if robot not in self._profiles:
            self._publish_feedback(
                plan_id, task_id, robot,
                status='failed', stage='config_error',
                detail=f'Unknown robot instance: {robot}',
            )
            return

        if not (skills[0] if skills else None):
            self._publish_feedback(
                plan_id, task_id, robot,
                status='failed', stage='config_error',
                detail='No required_skills specified.',
            )
            return

        self._robot_queues[robot].put(subtask)

    def _robot_worker_loop(self, robot: str) -> None:
        q = self._robot_queues[robot]
        while not self._stop_event.is_set():
            try:
                subtask = q.get(timeout=0.2)
            except queue.Empty:
                continue
            if subtask is None:
                q.task_done()
                break
            self._busy_robots.add(robot)
            try:
                self._remember_home_pose(robot)
                if subtask.get('internal') == 'park':
                    self._park_robot(robot)
                else:
                    self._handle_subtask(subtask)
                    if subtask.get('last_for_robot'):
                        self._clear_fixture_area(robot, subtask.get('task_id', ''))
            except Exception as exc:
                self.get_logger().error(f'[{robot}] Worker unhandled exception: {exc}')
            finally:
                self._busy_robots.discard(robot)
                q.task_done()

    def _handle_subtask(self, subtask: Dict[str, Any]) -> None:
        plan_id = subtask.get('plan_id', '')
        task_id = subtask.get('task_id', '')
        robot = subtask.get('robot', '')
        skills = subtask.get('required_skills', [])
        args = subtask.get('args', {})

        if robot not in self._profiles and not any(
            robot.startswith(prefix) for prefix in self._managed_prefixes
        ):
            return

        if robot not in self._profiles:
            self._publish_feedback(
                plan_id, task_id, robot,
                status='failed', stage='config_error',
                detail=f'Unknown robot instance: {robot}',
            )
            return

        skill = skills[0] if skills else None
        if not skill:
            self._publish_feedback(
                plan_id, task_id, robot,
                status='failed', stage='config_error',
                detail='No required_skills specified.',
            )
            return

        prof = self._profiles[robot]
        if skill in ('pick', 'place') and not prof.supports_manipulation:
            self._publish_feedback(
                plan_id, task_id, robot,
                status='failed', stage='unsupported_skill',
                detail=(
                    f"Robot '{robot}' (profile '{prof.profile_name}') "
                    f"does not support '{skill}'."
                ),
            )
            return

        if skill == 'navigate_to':
            if not prof.supports_navigation:
                self._publish_feedback(
                    plan_id, task_id, robot,
                    status='failed', stage='unsupported_skill',
                    detail=(
                        f"Robot '{robot}' (profile '{prof.profile_name}') "
                        f"does not support '{skill}'."
                    ),
                )
                return
            self._execute_navigate_to(plan_id, task_id, robot, args)
        elif skill == 'pick':
            self._execute_pick(plan_id, task_id, robot, args)
        elif skill == 'place':
            self._execute_place(plan_id, task_id, robot, args)
        else:
            self._publish_feedback(
                plan_id, task_id, robot,
                status='failed', stage='config_error',
                detail=f'Unknown skill: {skill}',
            )

    def _compute_nav_goal(
        self,
        robot: str,
        tx: float,
        ty: float,
        target_yaw: float,
        preferred_dist: float,
        max_standoff_dist: Optional[float] = None,
        preferred_approach_angles: Optional[Sequence[float]] = None,
        location_name: Optional[str] = None,
        fixture_pose: Optional[PoseEntry] = None,
        reserve: bool = False,
    ) -> Tuple[float, float, float]:
        prof = self._profiles[robot]
        robot_pose = self._get_robot_pose(robot)
        rx = robot_pose[0] if robot_pose is not None else None
        ry = robot_pose[1] if robot_pose is not None else None

        with self._nav_goal_lock:
            forbidden = self._build_forbidden_zones(robot)
            anchors = self._fixture_nav_anchors(location_name, fixture_pose, (tx, ty))

            if self._occ_map is not None:
                best = self._occ_map.find_standoff_pose_checked(
                    anchors[0][0], anchors[0][1], target_yaw, rx, ry, preferred_dist,
                    prof.robot_clearance_radius, max_standoff_dist=max_standoff_dist,
                    preferred_approach_angles=preferred_approach_angles,
                    forbidden_zones=forbidden,
                    turn_margin=self._TURN_SAFE_MARGIN_M,
                )
                if best is None and len(anchors) > 1:
                    valid: List[Tuple[float, Tuple[float, float, float]]] = []
                    ref_x = rx if rx is not None else anchors[0][0]
                    ref_y = ry if ry is not None else anchors[0][1]
                    for ax, ay in anchors[1:]:
                        cand = self._occ_map.find_standoff_pose_checked(
                            ax, ay, target_yaw, rx, ry, preferred_dist,
                            prof.robot_clearance_radius,
                            max_standoff_dist=max_standoff_dist,
                            preferred_approach_angles=preferred_approach_angles,
                            forbidden_zones=forbidden,
                            turn_margin=self._TURN_SAFE_MARGIN_M,
                        )
                        if cand is not None:
                            valid.append((math.hypot(cand[0] - ref_x, cand[1] - ref_y), cand))
                    if valid:
                        best = min(valid, key=lambda item: item[0])[1]

                if best is None:
                    self.get_logger().warn(
                        f'[{robot}] No collision-free standoff near ({tx:.2f}, {ty:.2f}) '
                        f'at {preferred_dist:.2f} m (max {max_standoff_dist}); using an '
                        'unchecked fallback goal that Nav2 may not reach.'
                    )
                    best = self._occ_map.find_standoff_pose(
                        anchors[0][0], anchors[0][1], target_yaw, rx, ry, preferred_dist,
                        prof.robot_clearance_radius, max_standoff_dist=max_standoff_dist,
                        preferred_approach_angles=preferred_approach_angles,
                    )
                gx, gy, gyaw = best
            else:
                chosen: Optional[Tuple[float, float, float]] = None
                candidates_xy: List[Tuple[float, float, float]] = []
                for idx, (ax, ay) in enumerate(anchors):
                    if preferred_approach_angles:
                        approach = float(preferred_approach_angles[0])
                    elif rx is not None and ry is not None:
                        approach = math.atan2(ry - ay, rx - ax)
                    else:
                        approach = target_yaw + math.pi
                    cx = ax + preferred_dist * math.cos(approach)
                    cy = ay + preferred_dist * math.sin(approach)
                    if all(math.hypot(cx - zx, cy - zy) >= zr for zx, zy, zr in forbidden):
                        cand = (cx, cy, math.atan2(ay - cy, ax - cx))
                        candidates_xy.append(cand)
                        if idx == 0:
                            chosen = cand
                            break
                if chosen is None and candidates_xy:
                    if rx is not None and ry is not None:
                        chosen = min(
                            candidates_xy, key=lambda c: math.hypot(c[0] - rx, c[1] - ry)
                        )
                    else:
                        chosen = candidates_xy[0]
                if chosen is not None:
                    gx, gy, gyaw = chosen
                else:
                    if preferred_approach_angles:
                        approach = float(preferred_approach_angles[0])
                    elif rx is not None and ry is not None:
                        approach = math.atan2(ry - ty, rx - tx)
                    else:
                        approach = target_yaw + math.pi
                    gx = tx + preferred_dist * math.cos(approach)
                    gy = ty + preferred_dist * math.sin(approach)
                    gyaw = math.atan2(ty - gy, tx - gx)

            if reserve:
                self._active_nav_goals[robot] = (gx, gy)
            return gx, gy, gyaw

    def _send_nav_goal(
        self,
        robot: str,
        gx: float,
        gy: float,
        gyaw: float,
        task_id: str,
        progress_timeout_sec: Optional[float] = None,
    ) -> Tuple[bool, str]:
        prof = self._profiles[robot]
        nav_client = self._nav_clients[robot]
        if not nav_client.wait_for_server(timeout_sec=5.0):
            return False, 'Nav2 action server not available.'

        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = gx
        goal.pose.pose.position.y = gy
        goal.pose.pose.position.z = 0.0
        goal.pose.pose.orientation = yaw_to_quaternion(gyaw)

        send_future = nav_client.send_goal_async(goal)
        if not self._wait_future(send_future, timeout_sec=10.0):
            return False, f'Timed out sending Nav2 goal for {task_id}.'

        goal_handle = send_future.result()
        if not goal_handle or not goal_handle.accepted:
            return False, f'Nav2 rejected goal ({gx:.2f}, {gy:.2f}) for {task_id}.'

        result_future = goal_handle.get_result_async()
        if progress_timeout_sec is None:
            if not self._wait_future(result_future, timeout_sec=prof.nav_timeout_sec):
                goal_handle.cancel_goal_async()
                return False, f'Nav2 timed out after {prof.nav_timeout_sec}s for {task_id}.'
        else:
            # Poll in short slices; cancel when the robot stops getting closer.
            elapsed = 0.0
            since_progress = 0.0
            best = None
            while not self._wait_future(result_future, timeout_sec=1.0):
                elapsed += 1.0
                since_progress += 1.0
                pose = self._get_robot_pose(robot)
                if pose is not None:
                    dist = math.hypot(gx - pose[0], gy - pose[1])
                    if best is None or dist < best - self._NAV_PROGRESS_MIN_M:
                        best = dist
                        since_progress = 0.0
                if since_progress >= progress_timeout_sec:
                    goal_handle.cancel_goal_async()
                    return False, (
                        f'No progress toward ({gx:.2f}, {gy:.2f}) for '
                        f'{progress_timeout_sec:.0f}s ({task_id}); goal looks blocked.'
                    )
                if elapsed >= prof.nav_timeout_sec:
                    goal_handle.cancel_goal_async()
                    return False, f'Nav2 timed out after {prof.nav_timeout_sec}s for {task_id}.'

        wrapped = result_future.result()
        if wrapped is None or wrapped.status != GoalStatus.STATUS_SUCCEEDED:
            status = wrapped.status if wrapped is not None else -1
            return False, f'Nav2 failed with status {status}.'
        return True, ''

    def _execute_navigate_to(
        self,
        plan_id: str,
        task_id: str,
        robot: str,
        args: Dict[str, Any],
    ) -> None:
        location = args.get('location')
        if not location:
            self._publish_feedback(
                plan_id, task_id, robot,
                status='failed', stage='navigate_to', detail="Missing 'location' in args.",
            )
            return

        pose = self._resolve_target_pose(location)
        if pose is None:
            self._publish_feedback(
                plan_id, task_id, robot,
                status='failed', stage='navigate_to',
                detail=f"Entity '{location}' not found in /world/{self._world_name}/pose/info.",
            )
            return

        prof = self._profiles[robot]
        tx, ty, _, quat = pose
        target_yaw = quaternion_to_yaw(*quat)
        is_fixture = self._is_large_fixture(location)
        broadside_angles: Optional[List[float]] = None
        if self._find_cargo_robot_profile(location) is not None:
            broadside_angles = self._cargo_broadside_angles(pose, self._get_robot_pose(robot))
        else:
            cargo_match = self._find_cargo_robot_at(tx, ty)
            if cargo_match is not None:
                broadside_angles = self._cargo_broadside_angles(
                    cargo_match[1], self._get_robot_pose(robot)
                )
        if broadside_angles is not None:
            pref_dist = max(prof.standoff_distance, 0.95)
            max_nav_dist: Optional[float] = None
        else:
            pref_dist = prof.standoff_distance if is_fixture else prof.manipulation_standoff
            max_nav_dist = None if is_fixture else prof.max_reach_m
        gx, gy, gyaw = self._compute_nav_goal(
            robot, tx, ty, target_yaw, pref_dist,
            max_standoff_dist=max_nav_dist,
            preferred_approach_angles=broadside_angles,
            location_name=location,
            fixture_pose=pose,
            reserve=True,
        )

        try:
            self.get_logger().info(
                f"[navigate_to] {task_id} -> '{location}' at ({tx:.2f}, {ty:.2f}) "
                f'goal=({gx:.2f}, {gy:.2f}, yaw={gyaw:.2f})'
            )
            self._publish_feedback(
                plan_id, task_id, robot,
                status='in_progress', stage='navigating', detail=f"Navigating to '{location}'.",
            )

            ok, err = self._navigate(robot, gx, gy, gyaw, task_id)
            if not ok:
                self._publish_feedback(
                    plan_id, task_id, robot, status='failed', stage='navigate_to', detail=err
                )
                return

            self._publish_feedback(
                plan_id, task_id, robot,
                status='success', stage='complete', detail=f"Reached '{location}'.",
            )
        finally:
            with self._nav_goal_lock:
                self._active_nav_goals.pop(robot, None)

    # ------------------------------------------------------------------ ramp transit
    _RAMP_CONTROL_PERIOD_S = 0.05
    _RAMP_POSE_LOST_S = 2.0

    def _navigate(
        self,
        robot: str,
        gx: float,
        gy: float,
        gyaw: float,
        task_id: str,
        progress_timeout_sec: Optional[float] = None,
    ) -> Tuple[bool, str]:
        """
        Drive to a goal that may be on another level.

        Nav2 only plans on one level (the map marks ramps lethal). For a goal on another
        level: take the ramp lock, Nav2 to the ramp entry point, follow the ramp path
        with cmd_vel (``_run_ramp_motion``), clear the costmaps, release the lock, then
        Nav2 to the goal.
        """
        # Pass the progress window only when set: a same-level trip is then the exact
        # call it was before ramp transits existed.
        nav_kwargs: Dict[str, Any] = (
            {} if progress_timeout_sec is None else {'progress_timeout_sec': progress_timeout_sec}
        )
        transit: Optional[Transit] = None
        if self._nav_layers is not None:
            pose = self._get_robot_pose(robot)
            if pose is not None:
                try:
                    transit = plan_transit(self._nav_layers, (pose[0], pose[1]), (gx, gy))
                except ValueError as exc:
                    return False, f'Cannot plan the trip for {task_id}: {exc}'
        if transit is None:
            return self._send_nav_goal(robot, gx, gy, gyaw, task_id, **nav_kwargs)

        log = self.get_logger()
        ramp = transit.ramp_name
        holder = self._ramp_gate.holder(ramp)
        if holder not in (None, robot):
            log.info(f'[ramp] {robot} waiting for {holder} to leave {ramp} ({task_id})')
        ok, err = self._ramp_gate.acquire(robot, ramp, RAMP_WAIT_TIMEOUT_S)
        if not ok:
            return False, f'{robot} cannot use the ramp: {err}'
        try:
            ex, ey, eyaw = transit.entry_pose
            ok, err = self._send_nav_goal(
                robot, ex, ey, eyaw, f'{task_id}_ramp_entry', **nav_kwargs
            )
            if not ok:
                return False, f'Could not reach the {ramp} entry point: {err}'
            log.info(f'[ramp] {robot} entering {ramp} {transit.direction} ({task_id})')
            ok, err = self._run_ramp_motion(robot, transit)
            if not ok:
                self._ramp_gate.mark_blocked(robot, ramp, err)
                log.error(f'[ramp] {robot} aborted on {ramp}: {err}. '
                          'The ramp is closed for the rest of this run.')
                return False, f'Ramp motion failed on {ramp}: {err}'
            log.info(f'[ramp] {robot} exited {ramp} ({task_id})')
            self._clear_costmaps(robot)
        finally:
            self._ramp_gate.release(robot, ramp)  # no-op once marked blocked
        return self._send_nav_goal(robot, gx, gy, gyaw, task_id, **nav_kwargs)

    def _other_robot_positions(self, robot: str) -> List[Tuple[float, float, float]]:
        """Positions of every other robot whose pose is known."""
        out: List[Tuple[float, float, float]] = []
        for other in self._profiles:
            if other == robot:
                continue
            pose = self._get_robot_pose(other)
            if pose is not None:
                out.append((pose[0], pose[1], pose[2]))
        return out

    def _ramp_control_loop(
        self, robot: str, step: Callable[[PoseEntry], Tuple[float, float, bool]],
        turning: bool, timeout_s: float, label: str,
    ) -> Tuple[bool, str]:
        """
        Run ``step(pose) -> (vx, wz, done)`` at a fixed rate until done.

        Pauses (robot stopped, clock held) while another robot is in the way, for at
        most ``BLOCKED_WAIT_S``. ``timeout_s`` counts sim time spent moving.
        """
        log = self.get_logger()
        last_ns = self.get_clock().now().nanoseconds
        moving_s = 0.0
        paused_s = 0.0
        pose_lost_s = 0.0
        paused = False
        try:
            while True:
                time.sleep(self._RAMP_CONTROL_PERIOD_S)
                now_ns = self.get_clock().now().nanoseconds
                dt = (now_ns - last_ns) * 1e-9 if last_ns > 0 else self._RAMP_CONTROL_PERIOD_S
                last_ns = now_ns
                pose = self._get_robot_pose(robot)
                if pose is None:
                    self._publish_cmd_vel(robot)
                    pose_lost_s += self._RAMP_CONTROL_PERIOD_S
                    if pose_lost_s >= self._RAMP_POSE_LOST_S:
                        return False, f'lost the robot pose during {label}'
                    continue
                pose_lost_s = 0.0
                yaw = quaternion_to_yaw(*pose[3])
                if robot_in_way((pose[0], pose[1], pose[2]), yaw,
                                self._other_robot_positions(robot), turning):
                    self._publish_cmd_vel(robot)
                    if not paused:
                        log.warn(f'[ramp] {robot} paused: another robot is in the way '
                                 f'({label})')
                        paused = True
                    paused_s += dt
                    if paused_s >= BLOCKED_WAIT_S:
                        return False, (f'another robot stayed in the way for '
                                       f'{BLOCKED_WAIT_S:.0f}s during {label}')
                    continue
                if paused:
                    log.info(f'[ramp] {robot} resumed ({label})')
                    paused = False
                vx, wz, done = step(pose)
                if done:
                    return True, ''
                moving_s += dt
                if moving_s >= timeout_s:
                    return False, f'{label} took longer than {timeout_s:.0f}s'
                self._publish_cmd_vel(robot, vx=vx, wz=wz)
        finally:
            self._publish_cmd_vel(robot)

    def _run_ramp_motion(self, robot: str, transit: Transit) -> Tuple[bool, str]:
        """
        Follow the ramp path, one straight stretch at a time.

        Before each stretch, turn in place only if the heading is more than
        SKIP_TURN_RAD off; then drive the stretch with pure pursuit.
        """
        path = merge_collinear(transit.path)
        worst_cross = 0.0
        for i in range(len(path) - 1):
            a, b = path[i], path[i + 1]
            target = heading(a, b)
            pose = self._get_robot_pose(robot)
            if pose is None or needs_turn(quaternion_to_yaw(*pose[3]), target):

                def turn_step(pose: PoseEntry, target: float = target
                              ) -> Tuple[float, float, bool]:
                    wz, done = turn_command(quaternion_to_yaw(*pose[3]), target)
                    return 0.0, wz, done

                ok, err = self._ramp_control_loop(
                    robot, turn_step, turning=True, timeout_s=30.0, label=f'turn {i + 1}'
                )
                if not ok:
                    return False, err

            cross_err: List[float] = []
            last_vx = [0.0]
            max_dv = ACCEL_MPS2 * self._RAMP_CONTROL_PERIOD_S

            def drive_step(pose: PoseEntry, a: Point2 = a, b: Point2 = b,
                           cross_err: List[float] = cross_err,
                           last_vx: List[float] = last_vx) -> Tuple[float, float, bool]:
                vx, wz, _, cross, done = segment_command(
                    (pose[0], pose[1]), quaternion_to_yaw(*pose[3]), a, b
                )
                cross_err.append(abs(cross))
                if abs(cross) > MAX_CROSS_TRACK_M:
                    raise _RampAbort(f'{abs(cross):.2f} m off the ramp path on segment {i + 1}')
                vx = min(vx, last_vx[0] + max_dv)     # smooth start, no jerk
                last_vx[0] = vx
                return vx, wz, done

            try:
                ok, err = self._ramp_control_loop(
                    robot, drive_step, turning=False, timeout_s=segment_timeout_s(a, b),
                    label=f'segment {i + 1}',
                )
            except _RampAbort as exc:
                return False, str(exc)
            if not ok:
                return False, err
            worst_cross = max([worst_cross, *cross_err])
        self.get_logger().info(
            f'[ramp] {robot} {transit.direction} {transit.ramp_name}: '
            f'largest cross-track error {worst_cross:.3f} m'
        )
        return True, ''

    def _clear_costmaps(self, robot: str) -> None:
        """Clear both Nav2 costmaps: the tilted lidar on the ramp marks the floor as obstacles."""
        for client in self._clear_costmap_clients.get(robot, []):
            if not client.wait_for_service(timeout_sec=2.0):
                self.get_logger().warn(f'[ramp] {robot}: {client.srv_name} not available')
                continue
            future = client.call_async(ClearEntireCostmap.Request())
            if not self._wait_future(future, timeout_sec=5.0):
                self.get_logger().warn(f'[ramp] {robot}: {client.srv_name} timed out')

    _YIELD_WAIT_S = 90.0

    def _remember_home_pose(self, robot: str) -> None:
        """Record where a robot was before its first subtask (its parking spot)."""
        if robot in self._home_poses:
            return
        pose = self._get_robot_pose(robot)
        if pose is not None:
            self._home_poses[robot] = (pose[0], pose[1], quaternion_to_yaw(*pose[3]))

    def _internal_nav(
        self, robot: str, x: float, y: float, yaw: float, label: str
    ) -> Tuple[bool, str]:
        """Nav2 move outside any mission subtask (no feedback), goal reserved meanwhile."""
        with self._nav_goal_lock:
            self._active_nav_goals[robot] = (x, y)
        try:
            return self._navigate(
                robot, x, y, yaw, f'{robot}_{label}',
                progress_timeout_sec=self._NAV_PROGRESS_WINDOW_S,
            )
        finally:
            with self._nav_goal_lock:
                self._active_nav_goals.pop(robot, None)

    def _park_robot(self, robot: str) -> None:
        """Drive an idle robot back to its start pose (internal, no mission feedback)."""
        home = self._home_poses.get(robot)
        if home is None or not self._profiles[robot].supports_navigation:
            return
        ok, err = self._internal_nav(robot, home[0], home[1], home[2], 'park')
        if ok:
            self.get_logger().info(
                f'[{robot}] Parked at its start pose ({home[0]:.2f}, {home[1]:.2f}).'
            )
        else:
            self.get_logger().warn(f'[{robot}] Parking failed: {err}')

    # Fixtures that robots work at from either long side. After its last subtask a
    # robot standing at one moves far enough away to block no standoff there, so
    # the other side stays free for the next robot.
    _CLEAR_AFTER_LAST_TASK = ('conveyor_belt',)
    _CLEAR_SEARCH_STEP_M = 0.25
    _CLEAR_SEARCH_SPAN_M = 2.0
    _CLEAR_ALONG_OFFSETS_M = (0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5)

    def _fixture_axis(
        self, name: str, pose: PoseEntry
    ) -> Optional[Tuple[float, float, float, float, float]]:
        """Return (cx, cy, ux, uy, half_length) of a fixture's long centre line."""
        dims = next(
            (d for prefix, d in self._fixture_dims.items() if name.startswith(prefix)),
            None,
        )
        if dims is None:
            return None
        yaw = quaternion_to_yaw(*pose[3])
        if dims[0] < dims[1]:
            yaw += math.pi / 2.0
        return (float(pose[0]), float(pose[1]), math.cos(yaw), math.sin(yaw),
                0.5 * max(dims[0], dims[1]))

    def _clear_distance(self, robot: str) -> Optional[float]:
        """
        Distance from a fixture's centre line at which `robot` blocks no standoff.

        Another robot working the fixture stands up to its standoff distance from
        the centre line and needs its clearance radius plus ours plus the
        separation margin. None when no other robot could come.
        """
        others = [
            o for name, o in self._profiles.items()
            if name != robot and o.supports_navigation
        ]
        if not others:
            return None
        return (
            max(o.standoff_distance + o.robot_clearance_radius for o in others)
            + self._profiles[robot].robot_clearance_radius
            + self._ROBOT_SEPARATION_MARGIN_M
        )

    def _clear_fixture_area(self, robot: str, task_id: str) -> None:
        """
        After a robot's last subtask, move it away from a two-sided fixture.

        Applies when the robot stands within `_clear_distance` of the centre line
        of a `_CLEAR_AFTER_LAST_TASK` fixture (e.g. after placing on, picking from
        or navigating to the conveyor belt). Searches outward on the robot's own
        side first, then the other side, for a collision-free pose clear of other
        robots and their goals; falls back to the start pose. The goal keeps the
        robot's current heading, so it backs straight out instead of turning
        round next to the fixture (Gazebo run: a 180 degree turn between the belt
        and the arm mount was stopped by the collision monitor).
        """
        prof = self._profiles[robot]
        clear = self._clear_distance(robot)
        pose = self._get_robot_pose(robot)
        if not prof.supports_navigation or clear is None or pose is None:
            return
        with self._pose_lock:
            snapshot = dict(self._pose_registry)
        px, py = pose[0], pose[1]
        for name, fpose in snapshot.items():
            if '::' in name or not name.startswith(self._CLEAR_AFTER_LAST_TASK):
                continue
            axis = self._fixture_axis(name, fpose)
            if axis is None:
                continue
            cx, cy, ux, uy, half = axis
            along = (px - cx) * ux + (py - cy) * uy
            t0 = max(-half, min(half, along))
            nx, ny = -uy, ux
            across = (px - cx) * nx + (py - cy) * ny
            if math.hypot(px - (cx + t0 * ux), py - (cy + t0 * uy)) >= clear:
                continue
            side = 1.0 if across >= 0.0 else -1.0
            target = self._find_clear_pose(robot, axis, t0, side, clear,
                                           yaw=quaternion_to_yaw(*pose[3]))
            self._clearing_robots.add(robot)
            try:
                if target is not None:
                    ok, err = self._internal_nav(robot, *target, 'clear')
                    if ok:
                        self.get_logger().info(
                            f'[{task_id}] {robot} finished its last subtask at {name}; moved '
                            f'clear to ({target[0]:.2f}, {target[1]:.2f}) so both sides stay free.'
                        )
                        return
                    self.get_logger().warn(
                        f'[{task_id}] {robot} could not move clear of {name}: {err}; '
                        'returning to its start pose.'
                    )
                else:
                    self.get_logger().warn(
                        f'[{task_id}] No free spot {clear:.2f} m from {name} for {robot}; '
                        'returning to its start pose.'
                    )
                self._park_robot(robot)
            finally:
                self._clearing_robots.discard(robot)
            return

    def _find_clear_pose(
        self,
        robot: str,
        axis: Tuple[float, float, float, float, float],
        t0: float,
        side: float,
        clear: float,
        yaw: Optional[float] = None,
    ) -> Optional[Tuple[float, float, float]]:
        """
        Return a free (x, y, yaw) at least `clear` from the axis; `side` first.

        The goal yaw is `yaw` (the robot's heading) when given, else facing away
        from the fixture.
        """
        cx, cy, ux, uy, _ = axis
        nx, ny = -uy, ux
        prof = self._profiles[robot]
        with self._nav_goal_lock:
            zones = self._build_forbidden_zones(robot)
        steps = int(round(self._CLEAR_SEARCH_SPAN_M / self._CLEAR_SEARCH_STEP_M))
        for s in (side, -side):
            for k in range(steps + 1):
                dist = clear + k * self._CLEAR_SEARCH_STEP_M
                for off in self._CLEAR_ALONG_OFFSETS_M:
                    t = t0 + off
                    x = cx + t * ux + s * dist * nx
                    y = cy + t * uy + s * dist * ny
                    if self._occ_map is not None and not self._occ_map.is_world_free(
                        x, y, clearance_radius=prof.robot_clearance_radius
                    ):
                        continue
                    if any(math.hypot(x - zx, y - zy) < sep for zx, zy, sep in zones):
                        continue
                    return x, y, yaw if yaw is not None else math.atan2(s * ny, s * nx)
        return None

    def _clear_idle_robots_near(
        self,
        robot: str,
        tx: float,
        ty: float,
        task_id: str,
        standoff: Optional[float] = None,
        max_standoff: Optional[float] = None,
        approach_angles: Optional[Sequence[float]] = None,
    ) -> None:
        """
        Send idle robots that block `robot`'s working spot back to their start pose.

        A robot that has finished its part of a hand-off stays where it placed the
        object, which can be the only free spot to pick it up from again. Idle
        means no subtask running or queued. Such a robot is parked only when no
        collision-free standoff (same search as the approach: `standoff`,
        `max_standoff`, `approach_angles`) is left with it standing where it is;
        this call then waits (bounded) until it has moved clear.
        """
        prof = self._profiles[robot]
        if not prof.supports_navigation:
            return
        movers: Dict[str, float] = {}
        for other, oprof in self._profiles.items():
            if other == robot or not oprof.supports_navigation:
                continue
            clearing = other in self._clearing_robots
            if not clearing and (
                other in self._busy_robots or not self._robot_queues[other].empty()
            ):
                continue
            radius = (
                prof.standoff_distance + prof.robot_clearance_radius
                + oprof.robot_clearance_radius + self._ROBOT_SEPARATION_MARGIN_M
            )
            pose = self._get_robot_pose(other)
            home = self._home_poses.get(other)
            if pose is None or math.hypot(pose[0] - tx, pose[1] - ty) > radius:
                continue
            if not clearing and (
                home is None or math.hypot(home[0] - tx, home[1] - ty) <= radius
            ):
                continue
            movers[other] = radius
        if not movers:
            return
        if self._occ_map is not None and standoff is not None:
            rpose = self._get_robot_pose(robot)
            with self._nav_goal_lock:
                free = self._occ_map.find_standoff_pose_checked(
                    tx, ty,
                    math.atan2(ty - rpose[1], tx - rpose[0]) if rpose is not None else 0.0,
                    rpose[0] if rpose is not None else None,
                    rpose[1] if rpose is not None else None,
                    standoff, prof.robot_clearance_radius,
                    max_standoff_dist=max_standoff,
                    preferred_approach_angles=approach_angles,
                    forbidden_zones=self._build_forbidden_zones(robot),
                )
            if free is not None:
                self.get_logger().info(
                    f'[{task_id}] Idle robot(s) {sorted(movers)} nearby but not blocking: '
                    f'a free standoff exists at ({free[0]:.2f}, {free[1]:.2f}).'
                )
                return
        to_park = [o for o in movers if o not in self._clearing_robots]
        self.get_logger().info(
            f'[{task_id}] Robot(s) {sorted(movers)} block every standoff near '
            f'({tx:.2f}, {ty:.2f}); waiting for them to move away '
            f'(sending {sorted(to_park)} to their start poses) before approaching.'
        )
        for other in to_park:
            self._robot_queues[other].put({'internal': 'park', 'robot': other})
        waited = 0.0
        while waited < self._YIELD_WAIT_S:
            pending = []
            for other, radius in movers.items():
                pose = self._get_robot_pose(other)
                parking = other in self._busy_robots or not self._robot_queues[other].empty()
                near = pose is not None and math.hypot(pose[0] - tx, pose[1] - ty) <= radius
                if parking and near:
                    pending.append(other)
            if not pending:
                return
            self._sim_sleep(1.0)
            waited += 1.0
        self.get_logger().warn(f'[{task_id}] Idle robot(s) still nearby after {waited:.0f}s.')

    def _publish_cmd_vel(
        self, robot: str, vx: float = 0.0, vy: float = 0.0, wz: float = 0.0
    ) -> None:
        pub = self._cmd_vel_pubs[robot]
        prof = self._profiles[robot]
        twist = Twist()
        twist.linear.x = float(vx)
        twist.linear.y = float(vy)
        twist.angular.z = float(wz)
        if prof.cmd_vel_stamped:
            msg = TwistStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = prof.base_frame
            msg.twist = twist
            pub.publish(msg)
        else:
            pub.publish(twist)

    def _drive_pulse(
        self, robot: str, vx: float, wz: float, sim_dur: float, vy: float = 0.0
    ) -> None:
        start_ns = self.get_clock().now().nanoseconds
        target_ns = start_ns + int(sim_dur * 1e9) if start_ns > 0 else 0
        wall_deadline = time.monotonic() + max(10.0, sim_dur * 18.0)
        while time.monotonic() < wall_deadline:
            self._publish_cmd_vel(robot, vx=vx, vy=vy, wz=wz)
            if target_ns > 0:
                if self.get_clock().now().nanoseconds >= target_ns:
                    break
            elif time.monotonic() >= (wall_deadline - max(10.0, sim_dur * 18.0) + sim_dur):
                break
            time.sleep(0.03)
        self._publish_cmd_vel(robot)
        self._sim_sleep(0.9)

    def _ensure_aligned(
        self,
        robot: str,
        tx: float,
        ty: float,
        task_id: str,
        max_dist: float,
        preferred_standoff: float,
        tight: bool = True,
        preferred_approach_angles: Optional[Sequence[float]] = None,
        cargo_pose: Optional[PoseEntry] = None,
        reachability_fn: Optional[Callable[[], Optional[bool]]] = None,
        nav_standoff: Optional[float] = None,
        location_name: Optional[str] = None,
        fixture_pose: Optional[PoseEntry] = None,
    ) -> Tuple[bool, str]:
        """Reposition `robot` until MoveIt IK (or fallback reach window) succeeds."""
        prof = self._profiles[robot]
        robot_pose = self._get_robot_pose(robot)
        if robot_pose is None:
            return False, f'Robot pose unavailable in /world/{self._world_name}/pose/info.'

        rx, ry, rz, rquat = robot_pose
        bx, by, _ = transform_world_to_base(tx, ty, rz, (rx, ry, rz), rquat)
        horiz = math.hypot(bx, by)
        self._pulse_origin.pop(robot, None)

        if not prof.supports_navigation:
            ik_ok = reachability_fn() if reachability_fn is not None else None
            if ik_ok is True:
                return True, ''
            if ik_ok is False:
                return False, (
                    f'Target unreachable by MoveIt IK: '
                    f'base=({bx:.3f}, {by:.3f}), horiz={horiz:.3f}'
                )
            max_allowed = max_dist + (0.06 if tight else 0.15)
            if horiz < prof.min_reach_m or horiz > max_allowed:
                return False, (
                    f'Target outside stationary arm reachability window: '
                    f'base=({bx:.3f}, {by:.3f}), horiz={horiz:.3f}'
                )
            return True, ''

        ik_ok: Optional[bool] = None
        if (
            reachability_fn is not None
            and bx > 0.25
            and prof.min_reach_m <= horiz <= max_dist + 0.35
        ):
            ik_ok = reachability_fn()
            if ik_ok is True:
                self.get_logger().info(
                    f'[{task_id}] MoveIt IK confirmed reachable from current pose; '
                    'skipping alignment.'
                )
                return True, ''

        in_bumper_cone = (
            cargo_pose is not None and _is_in_cargo_bumper_cone(cargo_pose, robot_pose)
        )
        needs_nav = (
            horiz > 1.25
            or horiz < prof.min_reach_m
            or bx < 0.25
            or in_bumper_cone
            or (ik_ok is False and not prof.fine_align_pulses)
        )
        nav_dist = nav_standoff if nav_standoff is not None else preferred_standoff
        nav_max_dist = max(max_dist, nav_dist)
        if needs_nav:
            target_yaw = math.atan2(ty - ry, tx - rx)
            ok, err = False, ''
            tried: List[Tuple[float, float]] = []
            try:
                for attempt in range(1, self._ALIGN_GOAL_ATTEMPTS + 1):
                    gx, gy, gyaw = self._compute_nav_goal(
                        robot, tx, ty, target_yaw, nav_dist,
                        max_standoff_dist=nav_max_dist,
                        preferred_approach_angles=preferred_approach_angles,
                        location_name=location_name,
                        fixture_pose=fixture_pose,
                        reserve=True,
                    )
                    if any(math.hypot(gx - px, gy - py) < self._BLOCKED_GOAL_RADIUS_M
                           for px, py in tried):
                        break  # the search has no other standoff to offer
                    tried.append((gx, gy))
                    try:
                        self.get_logger().info(
                            f'[{task_id}] Repositioning (attempt {attempt}) from '
                            f'base=({bx:.2f}, {by:.2f}) via Nav2 to '
                            f'({gx:.2f}, {gy:.2f}, yaw={gyaw:.2f})'
                        )
                        ok, err = self._send_nav_goal(
                            robot, gx, gy, gyaw, f'{task_id}_align',
                            progress_timeout_sec=self._NAV_PROGRESS_WINDOW_S,
                        )
                    finally:
                        with self._nav_goal_lock:
                            self._active_nav_goals.pop(robot, None)
                    if ok:
                        break
                    self.get_logger().warn(
                        f'[{task_id}] Standoff ({gx:.2f}, {gy:.2f}) failed: {err} '
                        'Trying another standoff.'
                    )
                    self._blocked_goals.setdefault(robot, []).append(
                        (gx, gy, self._BLOCKED_GOAL_RADIUS_M)
                    )
            finally:
                self._blocked_goals.pop(robot, None)
            if not ok:
                return False, f'Pre-manipulation alignment failed: {err}'
            self._sim_sleep(0.5)

            robot_pose = self._get_robot_pose(robot)
            if robot_pose is None:
                return False, 'Robot pose lost after Nav2 alignment.'
            rx, ry, rz, rquat = robot_pose
            bx, by, _ = transform_world_to_base(tx, ty, rz, (rx, ry, rz), rquat)
            horiz = math.hypot(bx, by)
            if reachability_fn is not None and bx > 0.25 and horiz >= prof.min_reach_m:
                ik_ok = reachability_fn()
                if ik_ok is True:
                    self.get_logger().info(
                        f'[{task_id}] MoveIt IK confirmed reachable after Nav2; '
                        'skipping fine pulses.'
                    )
                    return True, ''

        if prof.fine_align_pulses:
            dist_tol = 0.085 if tight else 0.12
            lat_tol = 0.055 if tight else 0.16
            yaw_tol = 0.070 if tight else 0.14
            max_pulses = 8 if reachability_fn is not None else 12
            best_horiz = horiz
            stall_count = 0

            for step in range(max_pulses):
                robot_pose = self._get_robot_pose(robot)
                if robot_pose is None:
                    return False, 'Robot pose lost during fine alignment.'
                rx, ry, rz, rquat = robot_pose
                bx, by, _ = transform_world_to_base(tx, ty, rz, (rx, ry, rz), rquat)
                horiz = math.hypot(bx, by)

                ik_res: Optional[bool] = None
                if step > 0 and reachability_fn is not None:
                    ik_res = (
                        reachability_fn()
                        if (bx > 0.25 and horiz >= prof.min_reach_m)
                        else False
                    )
                    if ik_res is True:
                        self._publish_cmd_vel(robot)
                        self._sim_sleep(0.3)
                        self.get_logger().info(
                            f'[{task_id}] MoveIt IK confirmed reachable after pulse {step}; '
                            'stopping alignment.'
                        )
                        return True, ''
                elif step == 0:
                    ik_res = ik_ok

                ryaw = quaternion_to_yaw(*rquat)
                target_yaw = math.atan2(ty - ry, tx - rx)
                yaw_err = math.atan2(math.sin(target_yaw - ryaw), math.cos(target_yaw - ryaw))
                ex = bx - preferred_standoff
                if (
                    (reachability_fn is None or ik_res is None)
                    and abs(ex) <= dist_tol
                    and abs(by) <= lat_tol
                    and abs(yaw_err) <= yaw_tol
                ):
                    break

                dur = max(
                    prof.min_pulse_duration_sec,
                    min(1.35, max(abs(ex) / 0.18, abs(yaw_err) / 0.28)),
                )
                vx = 0.0
                if (
                    ex > dist_tol
                    or (ex > 0.035 and (abs(yaw_err) > yaw_tol or ik_res is False))
                ):
                    vx = min(0.22, max(0.12, ex / dur))
                elif ex < -dist_tol:
                    vx = -min(0.12, max(0.08, -ex / dur))
                vy = max(-0.08, min(0.08, by / dur)) if abs(by) > lat_tol else 0.0
                wz = max(-0.28, min(0.28, yaw_err / dur)) if abs(yaw_err) > yaw_tol else 0.0
                if self._pulse_hits_robot(robot, vx, vy, dur):
                    self.get_logger().warn(
                        f'[{task_id}] align pulse {step} skipped: it would drive into '
                        'another robot (pulses bypass Nav2 and the collision monitor).'
                    )
                    break
                if vx > 0.0:
                    self._pulse_origin.setdefault(robot, (rx, ry))
                self._drive_pulse(robot, vx, wz, dur, vy=vy)
                self.get_logger().info(
                    f'[{task_id}] align pulse {step}: '
                    f'base=({bx:.3f}, {by:.3f}) yaw_err={yaw_err:.3f}'
                )

                if ex > dist_tol:
                    post_pose = self._get_robot_pose(robot)
                    if post_pose is not None:
                        pbx, pby, _ = transform_world_to_base(
                            tx, ty, post_pose[2], post_pose[:3], post_pose[3]
                        )
                        new_horiz = math.hypot(pbx, pby)
                        if new_horiz < best_horiz - 0.02:
                            best_horiz = new_horiz
                            stall_count = 0
                        else:
                            stall_count += 1
                            if stall_count >= 3:
                                self.get_logger().warn(
                                    f'[{task_id}] Physical alignment stall detected after 3 '
                                    f'forward pulses (horiz={new_horiz:.3f}); stopping pulse loop.'
                                )
                                break

            self._publish_cmd_vel(robot)
            self._sim_sleep(1.0)

        robot_pose = self._get_robot_pose(robot)
        if robot_pose is None:
            return False, 'Robot pose lost after alignment.'
        rx, ry, rz, rquat = robot_pose
        bx, by, _ = transform_world_to_base(tx, ty, rz, (rx, ry, rz), rquat)
        horiz = math.hypot(bx, by)

        if reachability_fn is not None:
            ik_final = (
                reachability_fn()
                if (bx > 0.25 and horiz >= prof.min_reach_m)
                else False
            )
            if ik_final is True:
                return True, ''
            if ik_final is False:
                return False, (
                    f'MoveIt IK unreachable after alignment: '
                    f'base=({bx:.3f}, {by:.3f}), horiz={horiz:.3f}'
                )

        max_lat = 0.10 if tight else 0.22
        max_horiz = max_dist + 0.06 if tight else max_dist + 0.15
        if bx <= 0.25 or horiz < prof.min_reach_m or horiz > max_horiz or abs(by) > max_lat:
            return False, (
                f'Alignment outside manipulation window: '
                f'base=({bx:.3f}, {by:.3f}), horiz={horiz:.3f}'
            )
        return True, ''

    _BACK_OUT_SPEED_M_S = 0.12
    _BACK_OUT_MAX_M = 0.80
    _BACK_OUT_MIN_M = 0.03

    def _back_out_after_pulses(self, robot: str, task_id: str) -> None:
        """
        Reverse straight back by the distance forward fine-align pulses drove.

        Pulses bypass Nav2 and can leave the footprint touching the fixture (e.g.
        the conveyor belt). Nav2 cannot plan out of a start pose in collision
        (MPPI finds no path, spin/backup report a collision), so the next
        navigate_to would fail. Backing out returns the robot to about the pose
        Nav2 brought it to. Skipped if it would drive into another robot.
        """
        origin = self._pulse_origin.pop(robot, None)
        pose = self._get_robot_pose(robot)
        if origin is None or pose is None:
            return
        yaw = quaternion_to_yaw(*pose[3])
        forward = (pose[0] - origin[0]) * math.cos(yaw) + (pose[1] - origin[1]) * math.sin(yaw)
        if forward < self._BACK_OUT_MIN_M:
            return
        dist = min(forward, self._BACK_OUT_MAX_M)
        v = self._BACK_OUT_SPEED_M_S
        dur = dist / v
        if self._pulse_hits_robot(robot, -v, 0.0, dur):
            self.get_logger().warn(
                f'[{task_id}] Not backing out {dist:.2f} m: it would drive into another robot.'
            )
            return
        self._drive_pulse(robot, -v, 0.0, dur)
        self.get_logger().info(
            f'[{task_id}] Backed out {dist:.2f} m from the fixture (undoing align pulses).'
        )

    _TURN_ROOM_TARGET_MARGIN_M = 0.25   # target half-size (pedestal ~0.15 m) + slack
    _TURN_ROOM_MAP_MARGIN_M = 0.10
    _TURN_ROOM_MAX_REVERSE_M = 0.60
    _TURN_ROOM_STEP_M = 0.05

    def _back_off_for_turn(self, robot: str, task_id: str, tx: float, ty: float) -> None:
        """
        Reverse straight back from a small target until a turn in place is safe.

        At a pick/place standoff (about 0.70-0.80 m) the footprint corner radius
        (`robot_clearance_radius`, 0.72 m for the Husky) reaches the target itself,
        so the first turn of the next navigate_to sweeps a corner over the pedestal
        (or, near a wall, into the wall). Nav2 then finds every motion in collision
        (MPPI, spin and backup fail). Only for targets with their own small blob in
        the map (pedestals); large fixtures such as the belt keep their own logic.
        """
        prof = self._profiles[robot]
        if self._occ_map is None or not prof.supports_navigation:
            return
        own = self._occ_map.target_cells(tx, ty)
        pose = self._get_robot_pose(robot)
        if not own or pose is None:
            return
        rx, ry = pose[0], pose[1]
        yaw = quaternion_to_yaw(*pose[3])
        need_target = prof.robot_clearance_radius + self._TURN_ROOM_TARGET_MARGIN_M
        turn_radius = prof.robot_clearance_radius + self._TURN_ROOM_MAP_MARGIN_M

        def turn_safe(px: float, py: float) -> bool:
            return (
                math.hypot(px - tx, py - ty) >= need_target
                and self._occ_map.is_world_free(px, py, turn_radius)
            )

        if turn_safe(rx, ry):
            return
        dist = None
        n_steps = int(round(self._TURN_ROOM_MAX_REVERSE_M / self._TURN_ROOM_STEP_M))
        for k in range(1, n_steps + 1):
            d = k * self._TURN_ROOM_STEP_M
            px, py = rx - d * math.cos(yaw), ry - d * math.sin(yaw)
            # The path behind must stay clear of everything but the target itself.
            if not self._occ_map.is_world_free(
                    px, py, prof.robot_clearance_radius, ignore_cells=own):
                break
            if turn_safe(px, py):
                dist = d
                break
        if dist is None:
            self.get_logger().warn(
                f'[{task_id}] No room to back off from ({tx:.2f}, {ty:.2f}) within '
                f'{self._TURN_ROOM_MAX_REVERSE_M:.2f} m; the next turn may touch it.'
            )
            return
        v = self._BACK_OUT_SPEED_M_S
        if self._pulse_hits_robot(robot, -v, 0.0, dist / v):
            self.get_logger().warn(
                f'[{task_id}] Not backing off {dist:.2f} m: it would drive into another robot.'
            )
            return
        self._drive_pulse(robot, -v, 0.0, dist / v)
        self._publish_cmd_vel(robot)
        self.get_logger().info(
            f'[{task_id}] Backed off {dist:.2f} m from ({tx:.2f}, {ty:.2f}) '
            'so the robot can turn in place.'
        )

    def _to_robot_base(
        self, robot: str, wx: float, wy: float, wz: float
    ) -> Optional[Tuple[float, float, float]]:
        robot_pose = self._get_robot_pose(robot)
        if robot_pose is None:
            return None
        rx, ry, rz, rquat = robot_pose
        return transform_world_to_base(wx, wy, wz, (rx, ry, rz), rquat)

    def _floor_z(self, x: float, y: float, z: float) -> float:
        """Height of the floor (ground or mezzanine) that an entity at (x, y, z) stands on."""
        if self._nav_layers is None:
            return 0.0
        return self._nav_layers.floor_z_for_point(x, y, z)

    def _infer_surface_z(self, location_name: str, fixture_pose: PoseEntry) -> float:
        for prefix, surf_z in self._fixture_surface_z.items():
            if location_name.startswith(prefix):
                return self._floor_z(*fixture_pose[:3]) + surf_z
        return fixture_pose[2] + 0.12

    def _find_cargo_robot_profile(self, location: str) -> Optional[RobotProfile]:
        """Return matching nav-only RobotProfile if `location` refers to a cargo robot."""
        for inst, prof in self._profiles.items():
            if not prof.supports_manipulation and location in (inst, prof.gazebo_model_name):
                return prof
        return None

    def _resolve_place_target(
        self, location: str, fallback_pose: PoseEntry
    ) -> Tuple[float, float, float, bool]:
        """Return `(x, y, surface_z, is_cargo_target)` for placing onto `location`."""
        cargo_prof = self._find_cargo_robot_profile(location)
        if cargo_prof is not None:
            if cargo_prof.tcp_frame:
                tf_pose = self._lookup_frame_in_map(
                    cargo_prof.tcp_frame, robot=cargo_prof.instance_id
                )
                if tf_pose is not None:
                    return tf_pose[0], tf_pose[1], tf_pose[2] + 0.022, True
            return (
                fallback_pose[0],
                fallback_pose[1],
                fallback_pose[2] + cargo_prof.cargo_surface_z_offset,
                True,
            )
        return (
            fallback_pose[0],
            fallback_pose[1],
            self._infer_surface_z(location, fallback_pose),
            False,
        )

    def _find_cargo_robot_at(
        self, wx: float, wy: float, radius_m: float = 0.55
    ) -> Optional[Tuple[RobotProfile, PoseEntry]]:
        """Return `(profile, pose)` if `(wx, wy)` lies within `radius_m` of a cargo robot."""
        with self._pose_lock:
            snapshot = dict(self._pose_registry)
        for inst, prof in self._profiles.items():
            if prof.supports_manipulation:
                continue
            for key in (inst, prof.gazebo_model_name):
                pose = snapshot.get(key)
                if pose is not None and math.hypot(pose[0] - wx, pose[1] - wy) <= radius_m:
                    return prof, pose
        return None

    def _is_inside_cargo_robot(self, wx: float, wy: float, radius_m: float = 0.40) -> bool:
        """Return True if `(wx, wy)` lies horizontally within `radius_m` of a cargo robot."""
        return self._find_cargo_robot_at(wx, wy, radius_m=radius_m) is not None

    def _cargo_broadside_angles(
        self,
        cargo_pose: PoseEntry,
        robot_pose: Optional[PoseEntry],
    ) -> List[float]:
        """Return the two broadside approach angles ordered closest-first to `robot_pose`."""
        cargo_yaw = quaternion_to_yaw(*cargo_pose[3])
        sides = [cargo_yaw + (math.pi / 2.0), cargo_yaw - (math.pi / 2.0)]
        if robot_pose is not None:
            robot_ang = math.atan2(robot_pose[1] - cargo_pose[1], robot_pose[0] - cargo_pose[0])
            sides.sort(
                key=lambda s: abs(math.atan2(math.sin(robot_ang - s), math.cos(robot_ang - s)))
            )
        return sides

    def _check_poses_ik(
        self, robot: str, poses: Sequence[PoseStamped]
    ) -> Optional[bool]:
        """Check MoveIt IK feasibility for `poses`, returning None if IK is unready."""
        moveit = self._moveit_clients.get(robot)
        if moveit is None or not moveit.is_ik_service_ready():
            return None
        prof = self._profiles[robot]
        cur_joints = self._get_joint_positions(robot)
        pre_fold_name = prof.srdf_states.get('pre_fold')
        seed = (
            moveit.get_group_state(prof.move_group_name, pre_fold_name)
            if pre_fold_name
            else None
        )
        return moveit.check_ik_reachable(
            prof.move_group_name,
            prof.tcp_frame,
            poses,
            cur_joints,
            seed_overrides=seed,
            avoid_collisions=True,
            timeout_sec=0.5,
        )

    def _pick_pitch_and_z_offset(
        self, prof: RobotProfile, bz: float, in_cargo_crate: bool
    ) -> Tuple[float, float]:
        """Compute wrist pitch and grasp Z offset adjusted for low cargo surfaces."""
        grasp_pitch = (
            max(prof.grasp_pitch_rad, 0.38) if in_cargo_crate else prof.grasp_pitch_rad
        )
        grasp_z_off = 0.055 if in_cargo_crate else 0.022
        if prof.supports_navigation and prof.tcp_approach_axis == 'x':
            if bz + grasp_z_off < -0.05:
                grasp_pitch = max(grasp_pitch, 0.60)
            elif bz + grasp_z_off < 0.0:
                grasp_pitch = max(grasp_pitch, 0.50)
        return grasp_pitch, grasp_z_off

    def _build_pick_poses(
        self,
        prof: RobotProfile,
        bx: float,
        by: float,
        bz: float,
        in_cargo_crate: bool,
    ) -> Tuple[PoseStamped, PoseStamped, PoseStamped]:
        """Construct `(pre_grasp_pose, grasp_pose, lift_pose)` in `prof.base_frame`."""
        grasp_pitch, grasp_z_off = self._pick_pitch_and_z_offset(prof, bz, in_cargo_crate)
        lift_x_off = 0.060 if in_cargo_crate else 0.045
        lift_z_off = 0.18 if in_cargo_crate else 0.22

        aim_yaw = (
            math.atan2(by, bx)
            if not prof.supports_navigation
            else math.atan2(by, max(bx - 0.15, 0.05))
        )
        lat_dx = -prof.grasp_lateral_offset_m * math.sin(aim_yaw)
        lat_dy = prof.grasp_lateral_offset_m * math.cos(aim_yaw)

        if not prof.supports_navigation:
            pre_x = bx - 0.08 * math.cos(aim_yaw) + lat_dx
            pre_y = by - 0.08 * math.sin(aim_yaw) + lat_dy
            pre_z = bz + 0.12
            grasp_x = bx - 0.015 * math.cos(aim_yaw) + lat_dx
            grasp_y = by - 0.015 * math.sin(aim_yaw) + lat_dy
            lift_x = bx - lift_x_off * math.cos(aim_yaw) + lat_dx
            lift_y = by - lift_x_off * math.sin(aim_yaw) + lat_dy
        else:
            pre_x = bx - 0.025 + lat_dx
            pre_y = by + lat_dy
            pre_z = bz + 0.15
            grasp_x = bx - 0.025 + lat_dx
            grasp_y = by + lat_dy
            lift_x = bx - lift_x_off + lat_dx
            lift_y = by + lat_dy

        pre_grasp_pose = self._make_base_pose_stamped(
            prof, pre_x, pre_y, pre_z, prof.grasp_roll_rad, grasp_pitch
        )
        grasp_pose = self._make_base_pose_stamped(
            prof, grasp_x, grasp_y, bz + grasp_z_off, prof.grasp_roll_rad, grasp_pitch
        )
        lift_pose = self._make_base_pose_stamped(
            prof, lift_x, lift_y, bz + lift_z_off, prof.grasp_roll_rad, grasp_pitch
        )
        return pre_grasp_pose, grasp_pose, lift_pose

    def _build_place_poses(
        self,
        prof: RobotProfile,
        bx_raw: float,
        by_raw: float,
        rz: float,
        surface_z: float,
        large_fixture: bool,
        is_cargo_target: bool,
        location_name: Optional[str] = None,
        fixture_pose: Optional[PoseEntry] = None,
        robot_pose: Optional[PoseEntry] = None,
    ) -> Tuple[PoseStamped, PoseStamped, PoseStamped, Tuple[float, float, float], float]:
        """Construct `(pre_place, place, retreat, (bx, by, bz), clear_z)` in base frame."""
        if large_fixture:
            dist = math.hypot(bx_raw, by_raw)
            if dist > prof.place_drop_standoff and dist > 1e-4:
                scale = prof.place_drop_standoff / dist
                bx, by = bx_raw * scale, by_raw * scale
            elif not prof.supports_navigation:
                bx, by = bx_raw, by_raw
            else:
                bx, by = max(0.55, bx_raw - 0.03), by_raw

            if location_name and fixture_pose is not None and robot_pose is not None:
                cand_wx, cand_wy, _ = transform_base_to_world(
                    bx, by, 0.0, robot_pose[:3], robot_pose[3]
                )
                drop_wx, drop_wy = self._clamp_drop_to_fixture_surface(
                    location_name, cand_wx, cand_wy, fixture_pose
                )
                bx, by, _ = transform_world_to_base(
                    drop_wx, drop_wy, surface_z, robot_pose[:3], robot_pose[3]
                )
        elif not prof.supports_navigation:
            raw_yaw = math.atan2(by_raw, bx_raw)
            target_bx = bx_raw - 0.015 * math.cos(raw_yaw)
            target_by = by_raw - 0.015 * math.sin(raw_yaw)
            reach_dist = math.hypot(target_bx, target_by)
            if reach_dist > prof.max_reach_m and reach_dist > 1e-4:
                scale = prof.max_reach_m / reach_dist
                bx, by = target_bx * scale, target_by * scale
            else:
                bx, by = target_bx, target_by
        else:
            target_bx = max(0.45, bx_raw - 0.025)
            target_by = by_raw
            reach_dist = math.hypot(target_bx, target_by)
            if reach_dist > prof.max_reach_m and reach_dist > 1e-4:
                scale = prof.max_reach_m / reach_dist
                bx, by = target_bx * scale, target_by * scale
            else:
                bx, by = target_bx, target_by

        clear_z = (
            max(prof.place_clear_z_offset, 0.10)
            if is_cargo_target else prof.place_clear_z_offset
        )
        drop_world_z = surface_z + clear_z
        bz = drop_world_z - rz

        aim_yaw = (
            math.atan2(by, bx)
            if not prof.supports_navigation
            else math.atan2(by, max(bx - 0.15, 0.05))
        )
        lat_dx = -prof.grasp_lateral_offset_m * math.sin(aim_yaw)
        lat_dy = prof.grasp_lateral_offset_m * math.cos(aim_yaw)
        place_pitch = prof.grasp_pitch_rad
        if prof.supports_navigation and prof.tcp_approach_axis == 'x' and (bz + 0.022) < 0.0:
            place_pitch = max(place_pitch, 0.50)

        pre_place_pose = self._make_base_pose_stamped(
            prof, bx + lat_dx, by + lat_dy, bz + 0.16, prof.grasp_roll_rad, place_pitch
        )
        place_pose = self._make_base_pose_stamped(
            prof, bx + lat_dx, by + lat_dy, bz + 0.022, prof.grasp_roll_rad, place_pitch
        )
        retreat_pose = self._make_base_pose_stamped(
            prof, bx + lat_dx, by + lat_dy, bz + 0.18, prof.grasp_roll_rad, place_pitch
        )
        return pre_place_pose, place_pose, retreat_pose, (bx, by, bz), clear_z

    def _release_support_fixture(self, robot: str, fixture_scene_ids: List[str]) -> bool:
        """
        Drop the support fixture from MoveIt's scene once the object is held.

        The attached object rests on (and may overlap) the fixture collider, e.g.
        the conveyor belt frame, so the lift's start state would be in collision.
        The lift moves straight up, away from it. Always returns True.
        """
        if fixture_scene_ids:
            self._scene_managers[robot].remove_objects(list(fixture_scene_ids))
            fixture_scene_ids.clear()
        return True

    def _add_nearby_fixture_obstacle(
        self,
        robot: str,
        target_x: float,
        target_y: float,
        preferred_fixture: Optional[str] = None,
        exclude_names: Sequence[str] = (),
    ) -> List[str]:
        """Register exact SDF colliders (or coarse fallback box) in MoveIt's PlanningScene."""
        with self._pose_lock:
            snapshot = dict(self._pose_registry)

        robot_names = tuple(self._profiles.keys()) + tuple(
            p.gazebo_model_name for p in self._profiles.values() if p.gazebo_model_name
        )
        collision_objs = build_world_collision_objects(
            snapshot,
            center_xy=(target_x, target_y),
            radius_m=1.8,
            world_includes=self._world_includes or None,
            exclude_names=tuple(exclude_names) + robot_names,
            frame_id='map',
        )
        if collision_objs and self._scene_managers[robot].add_collision_objects(collision_objs):
            return [obj.id for obj in collision_objs]

        best_name: Optional[str] = None
        best_dims: Optional[Tuple[float, float, float]] = None
        best_pose: Optional[PoseEntry] = None
        best_dist = 1.5

        for entity_name, pose_entry in snapshot.items():
            if preferred_fixture and entity_name != preferred_fixture and best_name is not None:
                continue
            dims = next(
                (d for prefix, d in self._fixture_dims.items() if entity_name.startswith(prefix)),
                None,
            )
            if dims is None:
                continue
            dist = math.hypot(pose_entry[0] - target_x, pose_entry[1] - target_y)
            if entity_name == preferred_fixture or dist < best_dist:
                best_name = entity_name
                best_dims = dims
                best_pose = pose_entry
                best_dist = dist if entity_name != preferred_fixture else -1.0

        if best_name is None or best_dims is None or best_pose is None:
            return []

        scene_id = f'fixture_{best_name}'
        center_z = self._floor_z(*best_pose[:3]) + 0.5 * best_dims[2]
        if self._scene_managers[robot].add_box(
            scene_id,
            best_dims,
            (best_pose[0], best_pose[1], center_z),
            orientation=best_pose[3],
            frame_id='map',
        ):
            return [scene_id]
        return []

    def _open_gripper(self, robot: str, label: str, pause_sim: float = 0.3) -> bool:
        prof = self._profiles[robot]
        moveit = self._moveit_clients[robot]
        if prof.gripper_mode == 'gripper_command':
            ok = bool(moveit.move_gripper_command(
                prof.gripper_open_position, prof.gripper_max_effort, label,
                result_timeout=self._GRIPPER_RESULT_TIMEOUT_S,
            ))
        else:
            state_name = prof.srdf_states.get('gripper_open', 'open')
            ok = moveit.move_to_named_state(
                prof.gripper_group_name, state_name, label,
                tol=prof.gripper_open_tolerance, vel_scale=0.5,
            )
        if ok:
            self._sim_sleep(pause_sim)
        else:
            knuckles = {
                k: round(v, 3) for k, v in self._get_joint_positions(robot).items()
                if 'knuckle' in k or 'finger' in k
            }
            self.get_logger().warn(
                f'[{label}] Gripper did not open (target {prof.gripper_open_position}); '
                f'finger joints now {knuckles}; attached={self._attached_objects.get(robot)}'
            )
        return ok

    _GRIPPER_RESULT_TIMEOUT_S = 4.0
    _GRIPPER_MIN_CLOSURE = 0.15

    def _gripper_closure(self, robot: str) -> Optional[float]:
        """Return the main finger (outer knuckle) joint position, 0 = fully open."""
        joints = self._get_joint_positions(robot)
        for name, value in joints.items():
            if name.endswith('left_knuckle_joint') and 'inner' not in name:
                return round(float(value), 3)
        return None

    def _close_gripper(self, robot: str, label: str, for_attach: bool = False) -> bool:
        prof = self._profiles[robot]
        moveit = self._moveit_clients[robot]
        if prof.gripper_mode == 'gripper_command':
            target_pos = (
                prof.gripper_attach_position
                if for_attach and prof.gripper_attach_position is not None
                else prof.gripper_closed_position
            )
            res = moveit.move_gripper_command(
                target_pos, prof.gripper_max_effort, label,
                result_timeout=self._GRIPPER_RESULT_TIMEOUT_S,
            )
            ok = bool(res)
            if res is None:
                # Fingers stopped on the object short of the target: that is a grasp.
                closed = self._gripper_closure(robot)
                ok = closed is not None and closed >= self._GRIPPER_MIN_CLOSURE
                self.get_logger().info(
                    f'[{label}] Fingers stopped at {closed} (target {target_pos}); '
                    + ('closed on the object.' if ok else 'not closed: treating as failed.')
                )
        else:
            key = 'gripper_attach' if for_attach else 'gripper_close'
            default_state = 'attach' if for_attach else 'close'
            state_name = prof.srdf_states.get(key, default_state)
            tol = prof.gripper_open_tolerance if for_attach else prof.gripper_closed_tolerance
            ok = moveit.move_to_named_state(
                prof.gripper_group_name, state_name, label, tol=tol, vel_scale=0.4
            )
        if ok:
            self._sim_sleep(1.0 if for_attach else 2.0)
        return ok

    def _move_arm_state(
        self,
        robot: str,
        state_key: str,
        label: str,
        vel_scale: float = 0.4,
        pause_sim: float = 0.3,
    ) -> bool:
        prof = self._profiles[robot]
        state_name = prof.srdf_states.get(state_key)
        if not state_name:
            return True
        ok = self._moveit_clients[robot].move_to_named_state(
            prof.move_group_name,
            state_name,
            label,
            tol=prof.arm_joint_tolerance,
            vel_scale=vel_scale,
        )
        if ok:
            self._sim_sleep(pause_sim)
        return ok

    def _make_base_pose_stamped(
        self,
        prof: RobotProfile,
        bx: float,
        by: float,
        bz: float,
        roll: float = 0.0,
        pitch: float = 0.0,
    ) -> PoseStamped:
        aim_yaw = (
            math.atan2(by, bx)
            if not prof.supports_navigation
            else math.atan2(by, max(bx - 0.15, 0.05))
        )
        if prof.tcp_approach_axis == 'z':
            qx, qy, qz, qw = z_approach_quat_tuple(aim_yaw, pitch)
        else:
            qx, qy, qz, qw = rpy_to_quat_tuple(roll, pitch, aim_yaw)
        ps = PoseStamped()
        ps.header.frame_id = prof.base_frame
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x = float(bx)
        ps.pose.position.y = float(by)
        ps.pose.position.z = float(bz)
        ps.pose.orientation.x = qx
        ps.pose.orientation.y = qy
        ps.pose.orientation.z = qz
        ps.pose.orientation.w = qw
        return ps

    def _move_arm_to_pose(
        self,
        robot: str,
        pose_stamped: PoseStamped,
        label: str,
        vel_scale: float = 0.35,
        pause_sim: float = 0.3,
        cartesian: bool = False,
    ) -> bool:
        prof = self._profiles[robot]
        moveit = self._moveit_clients[robot]
        cur_joints = self._get_joint_positions(robot)

        if cartesian:
            if moveit.execute_cartesian_path(
                prof.move_group_name, prof.tcp_frame, [pose_stamped.pose],
                prof.base_frame, label, cur_joints, vel_scale=vel_scale,
            ):
                self._sim_sleep(pause_sim)
                self._settle_tcp(robot, pose_stamped, label)
                return True

        pre_fold_name = prof.srdf_states.get('pre_fold')
        seed = (
            moveit.get_group_state(prof.move_group_name, pre_fold_name)
            if pre_fold_name
            else None
        )
        if moveit.move_to_pose(
            prof.move_group_name, prof.tcp_frame, pose_stamped, label,
            cur_joints, seed_overrides=seed, vel_scale=vel_scale,
            arm_tol=prof.arm_joint_tolerance,
        ):
            self._sim_sleep(pause_sim)
            self._settle_tcp(robot, pose_stamped, label)
            return True
        return False

    _APPROACH_MIN_FRACTION = 0.90

    def _move_to_approach_pose(
        self,
        robot: str,
        approach_pose: PoseStamped,
        final_pose: PoseStamped,
        label: str,
        vel_scale: float = 0.4,
    ) -> bool:
        """
        Move to `approach_pose` in a configuration with a collision-free straight approach.

        The straight Cartesian move from `approach_pose` to `final_pose` must plan
        fully. IK seeded from a single posture can land in a "wrist below" branch: for
        low targets (the conveyor belt) wrist_1 then hits the fixture half way
        down, the Cartesian descent stops and a free joint-space fallback makes
        the final approach unpredictable. Try a few seeds and keep the first
        solution whose descent plans fully; fall back to the plain move.
        """
        prof = self._profiles[robot]
        moveit = self._moveit_clients[robot]
        if not moveit.planning_services_ready():
            return self._move_arm_to_pose(robot, approach_pose, label, vel_scale=vel_scale)
        cur = self._get_joint_positions(robot)
        seeds: List[Tuple[str, Optional[Dict[str, float]]]] = []
        for key in ('pre_fold', 'home', 'carry'):
            state = prof.srdf_states.get(key)
            joints = moveit.get_group_state(prof.move_group_name, state) if state else None
            if joints and all(joints != s for _, s in seeds):
                seeds.append((key, joints))
        seeds.append(('current', None))

        tried: List[Dict[str, float]] = []
        for seed_name, seed in seeds:
            targets = moveit.ik_arm_targets(
                prof.move_group_name, prof.tcp_frame, approach_pose, cur, seed_overrides=seed
            )
            if not targets or any(
                all(abs(targets[k] - t.get(k, 1e9)) < 0.05 for k in targets) for t in tried
            ):
                continue
            tried.append(targets)
            start = dict(cur)
            start.update(targets)
            frac = moveit.cartesian_fraction(
                prof.move_group_name, prof.tcp_frame, [final_pose.pose], prof.base_frame, start
            )
            self.get_logger().info(
                f'[{label}] IK seed {seed_name!r}: Cartesian approach plans to {frac:.2f}'
            )
            if frac < self._APPROACH_MIN_FRACTION:
                continue
            if moveit.move_to_joints(
                prof.move_group_name, targets, label, tol=prof.arm_joint_tolerance,
                vel_scale=vel_scale,
            ):
                self._sim_sleep(0.3)
                self._settle_tcp(robot, approach_pose, label)
                return True
        self.get_logger().warn(
            f'[{label}] No IK seed gives a collision-free straight approach; '
            'using the default move.'
        )
        return self._move_arm_to_pose(robot, approach_pose, label, vel_scale=vel_scale)

    _TCP_REACH_TOL_M = 0.015
    _TCP_SETTLE_TOL_M = 0.008
    _TCP_SETTLE_TIMEOUT_S = 3.0

    def _tcp_error(self, robot: str, target: PoseStamped) -> Optional[Tuple[float, ...]]:
        """Return `(err, ex, ey, ez)` of the real TCP (TF from joint states) vs `target`."""
        prof = self._profiles[robot]
        if target.header.frame_id != prof.base_frame:
            return None
        tcp_world = self._get_tcp_world_pose(robot)
        tcp_b = self._to_robot_base(robot, *tcp_world[:3]) if tcp_world is not None else None
        if tcp_b is None:
            return None
        t = target.pose.position
        ex, ey, ez = tcp_b[0] - t.x, tcp_b[1] - t.y, tcp_b[2] - t.z
        return (math.sqrt(ex * ex + ey * ey + ez * ez), ex, ey, ez)

    def _settle_tcp(self, robot: str, target: PoseStamped, label: str) -> Optional[float]:
        """
        Wait until the TCP has actually arrived at the commanded pose.

        MoveIt reports success when the trajectory's time is up, but in Gazebo the
        arm lags its trajectory: right after "success" the TCP is still 4-10 cm
        short and needs 1.5-3 s (sim) to converge. Closing the gripper or
        attaching before then grasps (and welds) the object at that offset.
        """
        res = self._tcp_error(robot, target)
        waited = 0.0
        while (
            res is not None
            and res[0] > self._TCP_SETTLE_TOL_M
            and waited < self._TCP_SETTLE_TIMEOUT_S
        ):
            self._sim_sleep(0.1)
            waited += 0.1
            res = self._tcp_error(robot, target)
        if res is None:
            return None
        err, ex, ey, ez = res
        msg = (
            f'[{label}] TCP reach error {err:.3f} m after {waited:.1f}s settle '
            f'(actual - target in base = {ex:+.3f}, {ey:+.3f}, {ez:+.3f})'
        )
        if err > self._TCP_REACH_TOL_M:
            self.get_logger().warn(msg + ': the arm did not reach the commanded pose.')
        else:
            self.get_logger().info(msg)
        return err

    def _clear_attachment(self, robot: str, object_name: str) -> None:
        prof = self._profiles[robot]
        with self._attach_lock:
            if self._attached_objects.get(robot) == object_name:
                self._attached_objects[robot] = None
        if prof.use_kinematic_attach:
            self._gz_detach(robot)
            self._scene_managers[robot].detach_object(object_name, link_name=prof.tcp_frame)
            self._scene_managers[robot].remove_object(object_name)

    def _attach_kinematic_object(self, robot: str, object_name: str) -> Optional[str]:
        prof = self._profiles[robot]
        tcp_world = self._get_tcp_world_pose(robot)
        obj_pose = self._resolve_target_pose(object_name)
        if tcp_world is None or obj_pose is None:
            return f"Unable to verify attach proximity for '{object_name}'."
        dist = math.dist(tcp_world[:3], obj_pose[:3])
        tcp_b = self._to_robot_base(robot, *tcp_world[:3])
        obj_b = self._to_robot_base(robot, *obj_pose[:3])
        if tcp_b is not None and obj_b is not None:
            self.get_logger().info(
                f"[attach] '{object_name}': object - tcp in base = "
                f'({obj_b[0] - tcp_b[0]:+.3f}, {obj_b[1] - tcp_b[1]:+.3f}, '
                f'{obj_b[2] - tcp_b[2]:+.3f}) m, dist={dist:.3f} m'
            )
        if dist > prof.attach_max_distance_m:
            return (
                f"Gripper too far from '{object_name}' to attach "
                f'({dist:.3f}m > {prof.attach_max_distance_m:.3f}m).'
            )

        base_now = self._to_robot_base(robot, *obj_pose[:3])
        psm = self._scene_managers[robot]
        if base_now is None:
            self.get_logger().warn(
                f"[attach] Robot base pose unavailable; '{object_name}' not added to MoveIt scene."
            )
        elif not psm.add_box(
            object_name, prof.default_object_dims, base_now, frame_id=prof.base_frame
        ):
            self.get_logger().warn(f"[attach] MoveIt add_box failed for '{object_name}'.")
        elif not psm.attach_object(object_name, link_name=prof.tcp_frame):
            self.get_logger().warn(f"[attach] MoveIt attach_object failed for '{object_name}'.")

        if not self._gz_attach(robot, object_name):
            return f"Failed to publish Gazebo rigid attach for '{object_name}'."

        with self._attach_lock:
            self._attached_objects[robot] = object_name
        return None

    def _execute_pick(
        self,
        plan_id: str,
        task_id: str,
        robot: str,
        args: Dict[str, Any],
    ) -> None:
        object_name = args.get('object')
        if not object_name:
            self._publish_feedback(
                plan_id, task_id, robot, status='failed', stage='pick',
                detail="Missing 'object' in args.",
            )
            return

        pose = self._resolve_target_pose(object_name)
        if pose is None:
            self._publish_feedback(
                plan_id, task_id, robot, status='failed', stage='pick',
                detail=f"Object '{object_name}' not found in /world/{self._world_name}/pose/info.",
            )
            return

        prof = self._profiles[robot]
        wx, wy, pre_pick_z, _ = pose
        self._publish_feedback(
            plan_id, task_id, robot, status='in_progress', stage='pick_in_progress',
            detail=f"Picking '{object_name}'.",
        )

        cargo_match = self._find_cargo_robot_at(wx, wy, radius_m=0.55)
        in_cargo_crate = cargo_match is not None and math.hypot(
            cargo_match[1][0] - wx, cargo_match[1][1] - wy
        ) <= 0.40
        pref_dist = 0.80 if cargo_match is not None else prof.manipulation_standoff
        cargo_pose = cargo_match[1] if cargo_match is not None else None
        broadside_angles = (
            self._cargo_broadside_angles(cargo_pose, self._get_robot_pose(robot))
            if cargo_pose is not None
            else None
        )
        # An object resting on a large fixture (e.g. the conveyor belt) cannot be
        # approached at manipulation_standoff from the object itself: that spot
        # lies on the fixture. Stand off at the fixture's standoff distance,
        # square to its long side and straight across from the object (not
        # anywhere along the fixture, as a place may), then pulse closer.
        support = None if cargo_match is not None else self._support_fixture_of(
            wx, wy, pre_pick_z
        )
        support_name, support_pose = support if support is not None else (None, None)
        nav_standoff = 0.95 if cargo_pose is not None else None
        if support is not None:
            pref_dist = max(prof.manipulation_standoff, prof.max_reach_m - 0.08)
            nav_standoff = prof.standoff_distance
            broadside_angles = self._fixture_side_angles(
                support_name, support_pose, self._get_robot_pose(robot)
            )
            self.get_logger().info(
                f"[{task_id}] '{object_name}' rests on large fixture '{support_name}'; "
                f'approaching the fixture at {nav_standoff:.2f} m.'
            )

        def _check_pick_ik() -> Optional[bool]:
            cur_obj = self._resolve_target_pose(object_name) or pose
            base_pt_now = self._to_robot_base(robot, cur_obj[0], cur_obj[1], cur_obj[2])
            if base_pt_now is None:
                return None
            pre_g, g_pose, _ = self._build_pick_poses(
                prof, base_pt_now[0], base_pt_now[1], base_pt_now[2], in_cargo_crate
            )
            return self._check_poses_ik(robot, (pre_g, g_pose))

        if cargo_match is None:     # never park the cargo robot carrying the object
            approach_standoff = nav_standoff if nav_standoff is not None else pref_dist
            self._clear_idle_robots_near(
                robot, wx, wy, task_id, standoff=approach_standoff,
                max_standoff=max(prof.max_reach_m, approach_standoff),
                approach_angles=broadside_angles,
            )
        fixture_scene_ids = self._add_nearby_fixture_obstacle(
            robot, wx, wy, exclude_names=(object_name,)
        )
        try:
            ok, err = self._ensure_aligned(
                robot,
                wx,
                wy,
                task_id,
                prof.max_reach_m,
                pref_dist,
                tight=True,
                preferred_approach_angles=broadside_angles,
                cargo_pose=cargo_pose,
                reachability_fn=_check_pick_ik,
                nav_standoff=nav_standoff,
            )
            if not ok:
                self._publish_feedback(
                    plan_id, task_id, robot, status='failed', stage='pick', detail=err
                )
                return

            pose = self._resolve_target_pose(object_name)
            if pose is None:
                self._publish_feedback(
                    plan_id, task_id, robot, status='failed', stage='pick',
                    detail=f"Lost pose of '{object_name}'.",
                )
                return
            wx, wy, pre_pick_z, _ = pose
            base_pt = self._to_robot_base(robot, wx, wy, pre_pick_z)
            if base_pt is None:
                self._publish_feedback(
                    plan_id, task_id, robot, status='failed', stage='pick',
                    detail='Robot base pose unavailable.',
                )
                return

            if not (
                self._open_gripper(robot, f'{task_id}_open')
                and self._move_arm_state(robot, 'pre_fold', f'{task_id}_pre_fold', vel_scale=0.5)
            ):
                self._publish_feedback(
                    plan_id, task_id, robot, status='failed', stage='pick',
                    detail=f"MoveIt 2 failed during pick preparation for '{object_name}'.",
                )
                return

            # Re-sample object pose after B1 settles and arm is in pre_fold.
            pose_now = self._resolve_target_pose(object_name)
            base_pt_now = (
                self._to_robot_base(robot, pose_now[0], pose_now[1], pose_now[2])
                if pose_now is not None
                else None
            )
            if base_pt_now is not None:
                bx, by, bz = base_pt_now
                pre_pick_z = pose_now[2]
            else:
                bx, by, bz = base_pt

            pre_grasp_pose, planned_grasp, _ = self._build_pick_poses(
                prof, bx, by, bz, in_cargo_crate
            )

            if not self._move_to_approach_pose(
                robot, pre_grasp_pose, planned_grasp, f'{task_id}_pre_grasp', vel_scale=0.4
            ):
                self._publish_feedback(
                    plan_id, task_id, robot, status='failed', stage='pick',
                    detail=f"MoveIt 2 failed during pre-grasp for '{object_name}'.",
                )
                return

            # Re-sample again after pre_grasp extends the arm (COM pitch shift settled).
            pose_now = self._resolve_target_pose(object_name)
            base_pt_now = (
                self._to_robot_base(robot, pose_now[0], pose_now[1], pose_now[2])
                if pose_now is not None
                else None
            )
            if base_pt_now is not None:
                bx, by, bz = base_pt_now
                pre_pick_z = pose_now[2]

            _, grasp_pose, lift_pose = self._build_pick_poses(
                prof, bx, by, bz, in_cargo_crate
            )
            grasp_pitch, grasp_z_off = self._pick_pitch_and_z_offset(
                prof, bz, in_cargo_crate
            )
            self.get_logger().info(
                f'[{task_id}] Pick target ({object_name}): in_cargo={in_cargo_crate}, '
                f'base=({bx:.3f}, {by:.3f}, {bz:.3f}), z_off={grasp_z_off:.3f}, '
                f'pitch={grasp_pitch:.2f}'
            )

            obj_before_grasp = self._resolve_target_pose(object_name)
            if not self._move_arm_to_pose(
                robot,
                grasp_pose,
                f'{task_id}_grasp',
                vel_scale=0.25,
                pause_sim=0.4,
                cartesian=True,
            ):
                self._publish_feedback(
                    plan_id, task_id, robot, status='failed', stage='pick',
                    detail=f"MoveIt 2 failed during pick approach for '{object_name}'.",
                )
                return

            obj_after_grasp = self._resolve_target_pose(object_name)
            if obj_before_grasp is not None and obj_after_grasp is not None:
                shift = math.dist(obj_before_grasp[:3], obj_after_grasp[:3])
                if shift > 0.02:
                    self.get_logger().warn(
                        f"[{task_id}] '{object_name}' moved {shift:.3f} m during the grasp "
                        f'approach (pushed by the gripper?): '
                        f'{tuple(round(v, 3) for v in obj_before_grasp[:3])} -> '
                        f'{tuple(round(v, 3) for v in obj_after_grasp[:3])}'
                    )

            if prof.use_kinematic_attach:
                attach_err = self._attach_kinematic_object(robot, object_name)
                if attach_err is not None:
                    self._publish_feedback(
                        plan_id, task_id, robot, status='failed', stage='pick', detail=attach_err
                    )
                    return

            if not (
                self._close_gripper(
                    robot, f'{task_id}_close', for_attach=prof.use_kinematic_attach
                )
                and self._release_support_fixture(robot, fixture_scene_ids)
                and self._move_arm_to_pose(
                    robot,
                    lift_pose,
                    f'{task_id}_lift',
                    vel_scale=0.25,
                    pause_sim=0.5,
                    cartesian=True,
                )
            ):
                self._clear_attachment(robot, object_name)
                self._publish_feedback(
                    plan_id, task_id, robot, status='failed', stage='pick',
                    detail=f"MoveIt 2 failed during lift for '{object_name}'.",
                )
                return

            lift_z = self._confirm_object_z(robot, object_name, pre_pick_z + 0.08) or pre_pick_z
            if lift_z < pre_pick_z + 0.08:
                self._clear_attachment(robot, object_name)
                self._publish_feedback(
                    plan_id, task_id, robot, status='failed', stage='pick',
                    detail=(
                        f"Grasp verification failed for '{object_name}': "
                        f'z={lift_z:.3f}m vs {pre_pick_z:.3f}m'
                    ),
                )
                return

            if not (
                self._move_arm_state(
                    robot, 'carry_retract', f'{task_id}_carry_retract', vel_scale=0.25
                )
                and self._move_arm_state(
                    robot, 'carry', f'{task_id}_carry_cradle', vel_scale=0.15, pause_sim=0.5
                )
            ):
                self._clear_attachment(robot, object_name)
                self._publish_feedback(
                    plan_id, task_id, robot, status='failed', stage='pick',
                    detail=f"MoveIt 2 failed during carry tuck for '{object_name}'.",
                )
                return

            carry_z = self._confirm_object_z(robot, object_name, pre_pick_z + 0.08) or pre_pick_z
            if carry_z < pre_pick_z + 0.08:
                self._clear_attachment(robot, object_name)
                self._publish_feedback(
                    plan_id, task_id, robot, status='failed', stage='pick',
                    detail=(
                        f"Carry verification failed for '{object_name}': "
                        f'dropped to z={carry_z:.3f}m'
                    ),
                )
                return
        finally:
            if fixture_scene_ids:
                self._scene_managers[robot].remove_objects(fixture_scene_ids)

        self._back_out_after_pulses(robot, task_id)
        self._back_off_for_turn(robot, task_id, wx, wy)
        self._publish_feedback(
            plan_id, task_id, robot, status='success', stage='complete',
            detail=f"Picked '{object_name}'.",
        )

    def _execute_place(
        self,
        plan_id: str,
        task_id: str,
        robot: str,
        args: Dict[str, Any],
    ) -> None:
        location = args.get('location')
        if not location:
            self._publish_feedback(
                plan_id, task_id, robot, status='failed', stage='place',
                detail="Missing 'location' in args.",
            )
            return

        pose = self._resolve_target_pose(location)
        if pose is None:
            self._publish_feedback(
                plan_id, task_id, robot, status='failed', stage='place',
                detail=f"Location '{location}' not found in /world/{self._world_name}/pose/info.",
            )
            return

        prof = self._profiles[robot]
        with self._attach_lock:
            held_object = self._attached_objects.get(robot)
        object_name = args.get('object') or held_object or 'object'

        lx, ly, surface_z, is_cargo_target = self._resolve_place_target(location, pose)
        large_fixture = self._is_large_fixture(location)
        if large_fixture and not is_cargo_target:
            lx, ly = self._resolve_place_anchor(
                location, pose, self._get_robot_pose(robot)
            )
        self._publish_feedback(
            plan_id, task_id, robot, status='in_progress', stage='place_in_progress',
            detail=f"Placing '{object_name}' at '{location}'.",
        )

        drop_footprint = self._fixture_drop_footprint(location) if large_fixture else None
        narrow_large_fixture = drop_footprint is not None and min(drop_footprint) < 0.50
        max_dist = 1.02 if large_fixture else prof.max_reach_m
        place_reach_cap = (
            max(prof.min_reach_m, prof.max_reach_m - 0.06)
            if narrow_large_fixture
            else prof.max_reach_m
        )
        if narrow_large_fixture:
            pref_dist = min(prof.standoff_distance, max(prof.min_reach_m, prof.max_reach_m - 0.08))
        elif large_fixture:
            pref_dist = prof.standoff_distance
        elif is_cargo_target:
            pref_dist = 0.80
        else:
            pref_dist = prof.manipulation_standoff

        cargo_pose = pose if is_cargo_target else None
        broadside_angles = (
            self._cargo_broadside_angles(cargo_pose, self._get_robot_pose(robot))
            if cargo_pose is not None
            else None
        )

        def _check_place_ik() -> Optional[bool]:
            cur_rob = self._get_robot_pose(robot)
            if cur_rob is None:
                return None
            cur_loc = self._resolve_target_pose(location) or pose
            clx, cly, csurf_z, cis_cargo = self._resolve_place_target(location, cur_loc)
            if large_fixture and not cis_cargo:
                clx, cly = self._resolve_place_anchor(location, cur_loc, cur_rob)
            crx, cry, crz, crquat = cur_rob
            cbx_raw, cby_raw, _ = transform_world_to_base(
                clx, cly, csurf_z, (crx, cry, crz), crquat
            )
            if not large_fixture and math.hypot(cbx_raw, cby_raw) > prof.max_reach_m:
                return False
            pre_p, p_pose, _, (pbx, pby, _), _ = self._build_place_poses(
                prof, cbx_raw, cby_raw, crz, csurf_z, large_fixture, cis_cargo,
                location_name=location, fixture_pose=cur_loc, robot_pose=cur_rob,
            )
            if math.hypot(pbx, pby) > place_reach_cap:
                return False
            return self._check_poses_ik(robot, (pre_p, p_pose))

        if not large_fixture and not is_cargo_target:
            # Small fixtures (pedestals) have a single working spot; a wide
            # fixture offers other spots along it instead.
            self._clear_idle_robots_near(
                robot, lx, ly, task_id, standoff=pref_dist,
                max_standoff=max(max_dist, pref_dist), approach_angles=broadside_angles,
            )
        fixture_scene_ids = self._add_nearby_fixture_obstacle(
            robot, lx, ly, preferred_fixture=location, exclude_names=(object_name,)
        )
        try:
            ok, err = self._ensure_aligned(
                robot,
                lx,
                ly,
                task_id,
                max_dist,
                pref_dist,
                tight=not large_fixture,
                preferred_approach_angles=broadside_angles,
                cargo_pose=cargo_pose,
                reachability_fn=_check_place_ik,
                nav_standoff=0.95 if cargo_pose is not None else None,
                location_name=location if large_fixture and not is_cargo_target else None,
                fixture_pose=pose if large_fixture and not is_cargo_target else None,
            )
            if not ok:
                self._publish_feedback(
                    plan_id, task_id, robot, status='failed', stage='place', detail=err
                )
                return

            robot_pose = self._get_robot_pose(robot)
            if robot_pose is None:
                self._publish_feedback(
                    plan_id, task_id, robot, status='failed', stage='place',
                    detail='Robot base pose unavailable.',
                )
                return

            pose_now = self._resolve_target_pose(location)
            if pose_now is not None:
                pose = pose_now
                lx, ly, surface_z, _ = self._resolve_place_target(location, pose_now)
                if large_fixture and not is_cargo_target:
                    lx, ly = self._resolve_place_anchor(location, pose_now, robot_pose)

            rx, ry, rz, rquat = robot_pose
            bx_raw, by_raw, _ = transform_world_to_base(lx, ly, surface_z, (rx, ry, rz), rquat)
            pre_place_pose, place_pose, retreat_pose, (bx, by, bz), clear_z = (
                self._build_place_poses(
                    prof, bx_raw, by_raw, rz, surface_z, large_fixture, is_cargo_target,
                    location_name=location, fixture_pose=pose, robot_pose=robot_pose,
                )
            )
            drop_wx, drop_wy, _ = transform_base_to_world(bx, by, bz, (rx, ry, rz), rquat)
            self.get_logger().info(
                f'[{task_id}] Place target ({location}): world=({drop_wx:.3f}, {drop_wy:.3f}, '
                f'surf_z={surface_z:.3f}, clear_z={clear_z:.3f}) -> '
                f'base=({bx:.3f}, {by:.3f}, {bz:.3f})'
            )

            descend_ok = (
                self._move_to_approach_pose(
                    robot, pre_place_pose, place_pose, f'{task_id}_pre_place', vel_scale=0.30
                )
                and self._move_arm_to_pose(
                    robot, place_pose, f'{task_id}_place_descend',
                    vel_scale=0.25, pause_sim=0.3, cartesian=True,
                )
            )
            if not descend_ok:
                self._publish_feedback(
                    plan_id, task_id, robot, status='failed', stage='place',
                    detail=f"MoveIt 2 failed during place approach at '{location}'.",
                )
                return

            released = self._open_gripper(robot, f'{task_id}_release', pause_sim=0.3)
            if not released and prof.use_kinematic_attach and object_name != 'object':
                # Fingers jammed against the welded object (or a neighbour): drop
                # the weld first so the object can settle, then open again.
                self.get_logger().warn(
                    f"[{task_id}] Release stalled; detaching '{object_name}' and retrying."
                )
                with self._attach_lock:
                    if self._attached_objects.get(robot) == object_name:
                        self._attached_objects[robot] = None
                self._gz_detach(robot)
                self._sim_sleep(0.5)
                released = self._open_gripper(robot, f'{task_id}_release_retry', pause_sim=0.3)
            if not released:
                self._publish_feedback(
                    plan_id, task_id, robot, status='failed', stage='place',
                    detail=f"MoveIt 2 failed to open gripper during place at '{location}'.",
                )
                return

            if prof.use_kinematic_attach and object_name != 'object':
                with self._attach_lock:
                    if self._attached_objects.get(robot) == object_name:
                        self._attached_objects[robot] = None
                self._gz_detach(robot)
                self._scene_managers[robot].detach_object(object_name, link_name=prof.tcp_frame)
                self._scene_managers[robot].remove_object(object_name)
                self._sim_sleep(0.35)

            if not (
                self._move_arm_to_pose(
                    robot, retreat_pose, f'{task_id}_retreat', vel_scale=0.35, cartesian=True
                )
                and self._move_arm_state(
                    robot, 'home', f'{task_id}_stow', vel_scale=0.4, pause_sim=0.5
                )
            ):
                self._publish_feedback(
                    plan_id, task_id, robot, status='failed', stage='place',
                    detail=f"MoveIt 2 failed during release/retreat at '{location}'.",
                )
                return
        finally:
            if fixture_scene_ids:
                self._scene_managers[robot].remove_objects(fixture_scene_ids)

        if object_name != 'object':
            with self._pose_lock:
                obj_pose = self._pose_registry.get(object_name)
            if obj_pose is not None:
                ox, oy, oz, _ = obj_pose
                horiz_err = math.hypot(ox - drop_wx, oy - drop_wy)
                self.get_logger().info(
                    f'[{task_id}] Post-place verify ({object_name}): '
                    f'obj=({ox:.3f}, {oy:.3f}, {oz:.3f}) '
                    f'vs target=({drop_wx:.3f}, {drop_wy:.3f}, surf_z={surface_z:.3f}) '
                    f'horiz_err={horiz_err:.3f}'
                )
                if horiz_err > 1.25 or oz < surface_z - 0.05:
                    self._publish_feedback(
                        plan_id, task_id, robot, status='failed', stage='place',
                        detail=(
                            f"Place verification failed for '{object_name}' at '{location}': "
                            f'obj=({ox:.3f}, {oy:.3f}, {oz:.3f})'
                        ),
                    )
                    return

        self._back_out_after_pulses(robot, task_id)
        if not large_fixture and not is_cargo_target:
            self._back_off_for_turn(robot, task_id, pose[0], pose[1])
        self._publish_feedback(
            plan_id, task_id, robot, status='success', stage='complete',
            detail=f"Placed '{object_name}' at '{location}'.",
        )

    def _publish_feedback(
        self,
        plan_id: str,
        task_id: str,
        robot: str,
        status: str,
        stage: str,
        detail: str = '',
    ) -> None:
        payload = json.dumps({
            'plan_id': plan_id,
            'task_id': task_id,
            'robot': robot,
            'status': status,
            'stage': stage,
            'detail': detail,
        })
        msg = String()
        msg.data = payload
        self._feedback_pub.publish(msg)
        self.get_logger().info(
            f'[feedback] task={task_id} status={status} stage={stage} detail={detail}'
        )


def main(args: Any = None) -> None:
    """Run the TEMPO multi-robot controller node."""
    rclpy.init(args=args)
    node = MobileRobotController()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
