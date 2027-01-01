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

"""Unit tests for multi-robot MobileRobotController, MoveIt 2 helpers, and PlanningSceneManager."""

import json
import math
import os
import threading
import time
from unittest.mock import MagicMock

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from moveit_msgs.msg import CollisionObject
import pytest
import rclpy
from robot_controllers.geometry_utils import (
    transform_base_to_world,
    transform_world_to_base,
    yaw_quat_tuple,
    yaw_to_quaternion,
)
from robot_controllers.mobile_robot_controller import _load_config, MobileRobotController
from robot_controllers.moveit_client import (
    MoveItRobotClient,
    parse_srdf_group_states,
    unwrap_ik_solution,
)
from robot_controllers.planning_scene_manager import PlanningSceneManager
from robot_controllers.sdf_scene_loader import (
    build_world_collision_objects,
    parse_model_sdf_collisions,
    parse_world_sdf_includes,
)
from std_msgs.msg import String


def _init_node_with_poses():
    node = MobileRobotController()
    node._pose_registry['b1z1'] = (1.0, 2.0, 0.56, (0.0, 0.0, 0.0, 1.0))
    node._joint_positions['b1z1_1'].update({
        'joint1': 0.0,
        'joint2': 1.8,
        'joint3': -0.95,
        'joint4': -0.85,
        'joint5': 0.0,
        'joint6': 1.57,
    })
    psm = MagicMock()
    psm.add_box.return_value = True
    psm.add_collision_objects.return_value = True
    psm.attach_object.return_value = True
    psm.detach_object.return_value = True
    psm.remove_object.return_value = True
    psm.remove_objects.return_value = True
    node._scene_managers['b1z1_1'] = psm
    node._gz_node = MagicMock()
    node._gz_node.request.return_value = (True, MagicMock(data=True))
    return node


def test_controller_config_exposes_b1z1_and_husky_profiles():
    """Verify multi-robot config supports both b1z1 and husky_ur5e without named_locations."""
    cfg = _load_config()
    assert 'named_locations' not in cfg.get('navigation', {})
    assert 'b1z1' in cfg['robot_profiles']
    assert 'husky_ur5e' in cfg['robot_profiles']
    assert 'b2_cargo' in cfg['robot_profiles']
    assert cfg['robot_profiles']['b1z1']['namespace'] == '/b1z1'
    assert cfg['robot_profiles']['husky_ur5e']['namespace'] == '/a200_0000'
    assert cfg['robot_profiles']['husky_ur5e']['manipulation']['gripper_mode'] == 'gripper_command'
    assert cfg['robot_profiles']['b2_cargo']['namespace'] == '/b2_cargo'
    assert cfg['robot_profiles']['b2_cargo']['supports_manipulation'] is False
    assert cfg['robot_instances']['b2_cargo_1'] == 'b2_cargo'
    assert 'husky_a200' in cfg['robot_profiles']
    assert cfg['robot_profiles']['husky_a200']['namespace'] == '/a200_0001'
    assert cfg['robot_profiles']['husky_a200']['supports_manipulation'] is False
    assert cfg['robot_instances']['husky_a200_1'] == 'husky_a200'


def test_parse_srdf_group_states():
    srdf = """
    <robot name="b1z1">
      <group_state name="pre_fold" group="z1_arm">
        <joint name="joint1" value="0.0"/>
        <joint name="joint6" value="1.57"/>
      </group_state>
      <group_state name="open" group="z1_gripper">
        <joint name="jointGripper" value="-1.50"/>
      </group_state>
    </robot>
    """
    parsed = parse_srdf_group_states(srdf)
    assert math.isclose(parsed['z1_arm']['pre_fold']['joint6'], 1.57)
    assert math.isclose(parsed['z1_gripper']['open']['jointGripper'], -1.50)


def test_kinematic_attach_uses_tf_pose_and_updates():
    """Verify proximity gating, TF2 TCP tracking, MoveIt attach, and Gazebo set_pose."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        pinch_quat = (math.sin(math.pi / 4.0), 0.0, 0.0, math.cos(math.pi / 4.0))
        tcp_pos = (1.65, 2.0, 0.72)
        node._lookup_frame_in_map = MagicMock(return_value=(*tcp_pos, pinch_quat))
        node._gz_attach_pubs['b1z1_1'] = MagicMock()
        node._gz_attach_pubs['b1z1_1'].publish.return_value = True
        node._gz_detach_pubs['b1z1_1'] = MagicMock()
        node._gz_detach_pubs['b1z1_1'].publish.return_value = True

        prof = node._profiles['b1z1_1']
        assert math.isclose(prof.grasp_pitch_rad, 0.26)
        assert math.isclose(prof.grasp_lateral_offset_m, 0.028)

        # Out-of-range object must be rejected before attaching.
        node._pose_registry['far_box'] = (
            tcp_pos[0] + 0.50, tcp_pos[1], tcp_pos[2], (0.0, 0.0, 0.0, 1.0)
        )
        err = node._attach_kinematic_object('b1z1_1', 'far_box')
        assert err is not None and 'too far' in err
        assert node._attached_objects['b1z1_1'] is None

        # Object within attach_max_distance_m attaches in MoveIt + Gazebo DynamicAttachSystem.
        node._pose_registry['small_crate'] = (
            tcp_pos[0] + 0.05, tcp_pos[1], tcp_pos[2], (0.0, 0.0, 0.0, 1.0)
        )
        err = node._attach_kinematic_object('b1z1_1', 'small_crate')
        assert err is None
        assert node._attached_objects['b1z1_1'] == 'small_crate'
        node._scene_managers['b1z1_1'].add_box.assert_called_once()
        node._scene_managers['b1z1_1'].attach_object.assert_called_once_with(
            'small_crate', link_name='b1z1_gripper_tcp'
        )
        attach_pub = node._gz_attach_pubs['b1z1_1']
        assert attach_pub.publish.called
        assert attach_pub.publish.call_args[0][0].data == 'small_crate'

        # Detaching publishes Gazebo detach, clears state, and removes from MoveIt scene.
        node._clear_attachment('b1z1_1', 'small_crate')
        assert node._attached_objects['b1z1_1'] is None
        assert node._gz_detach_pubs['b1z1_1'].publish.called
        node._scene_managers['b1z1_1'].detach_object.assert_called_once_with(
            'small_crate', link_name='b1z1_gripper_tcp'
        )
        node._scene_managers['b1z1_1'].remove_object.assert_called_once_with('small_crate')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_execute_place_verifies_held_object_even_when_args_omit_object():
    """Verify _execute_place verifies and clears _attached_objects even if args lacks 'object'."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        node._pose_registry['Packing_Station'] = (1.72, 2.0, 0.0, (0.0, 0.0, 0.0, 1.0))
        node._attached_objects['b1z1_1'] = 'graspable_box'
        node._ensure_aligned = MagicMock(return_value=(True, ''))
        node._move_arm_to_pose = MagicMock(return_value=True)
        node._open_gripper = MagicMock(return_value=True)
        node._move_arm_state = MagicMock(return_value=True)
        feedbacks = []
        node._publish_feedback = lambda *a, **kw: feedbacks.append((a, kw))

        node._execute_place('plan_1', 'T4', 'b1z1_1', {'location': 'Packing_Station'})
        assert node._attached_objects['b1z1_1'] is None
        assert feedbacks[-1][1]['status'] == 'success'
        assert 'graspable_box' in feedbacks[-1][1]['detail']
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_navigate_standoff_distinguishes_fixtures_from_objects():
    rclpy.init()
    node = _init_node_with_poses()
    try:
        assert node._is_large_fixture('Picking_Shelves.001')
        assert node._is_large_fixture('Packing_Station')
        assert node._is_large_fixture('Pallet_Standard_2')
        assert not node._is_large_fixture('arbitrary_cube_1')
        assert not node._is_large_fixture('graspable_box')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_confirm_object_z_waits_for_bridged_pose():
    rclpy.init()
    node = _init_node_with_poses()
    try:
        node._profiles['b1z1_1'].use_kinematic_attach = False
        node._pose_registry['crate'] = (1.0, 2.0, 0.70, (0.0, 0.0, 0.0, 1.0))

        z_stale = node._confirm_object_z('b1z1_1', 'crate', 0.90, timeout_sec=0.4)
        assert z_stale is not None and math.isclose(z_stale, 0.70, abs_tol=1e-9)

        node._pose_registry['crate'] = (1.0, 2.0, 0.95, (0.0, 0.0, 0.0, 1.0))
        z_ok = node._confirm_object_z('b1z1_1', 'crate', 0.90, timeout_sec=1.0)
        assert z_ok is not None and z_ok >= 0.90
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_planning_scene_manager_namespacing_and_attach_detach():
    """Verify PlanningSceneManager uses namespaced services and custom touch_links."""
    rclpy.init()
    node = rclpy.create_node('test_psm_node')
    try:
        custom_links = ['b1z1_gripper_tcp', 'b1z1_gripperStator']
        psm = PlanningSceneManager(
            node, spin_locally=False, namespace='b1z1', touch_links=custom_links
        )
        assert psm._apply_srv_name == '/b1z1/apply_planning_scene'
        assert psm._get_srv_name == '/b1z1/get_planning_scene'

        sent_scenes = []
        psm.apply_scene_diff = lambda scene: sent_scenes.append(scene) or True

        assert psm.add_box(
            'cargo_1', (0.1, 0.08, 0.06), (0.7, 0.0, 0.1), frame_id='b1z1_base_link'
        )
        assert psm.attach_object('cargo_1', link_name='b1z1_gripper_tcp')
        assert 'cargo_1' in psm._tracked_attached
        assert psm.detach_object('cargo_1')
        assert 'cargo_1' not in psm._tracked_attached
        assert psm.remove_object('cargo_1')
        assert 'cargo_1' not in psm._tracked_objects

        assert sent_scenes[0].world.collision_objects[0].header.frame_id == 'b1z1_base_link'
        attached = sent_scenes[1].robot_state.attached_collision_objects[0]
        assert attached.link_name == 'b1z1_gripper_tcp'
        assert attached.object.operation == CollisionObject.ADD
        assert list(attached.touch_links) == custom_links
        assert sent_scenes[2].robot_state.attached_collision_objects[0].object.operation == (
            CollisionObject.REMOVE
        )
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_subtask_queue_serializes_wave_without_blocking_callback():
    """Verify _subtask_callback returns immediately and worker executes queued tasks in order."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        started_first = threading.Event()
        release_first = threading.Event()
        executed = []

        def fake_nav(plan_id, task_id, robot, args):
            executed.append(('start', task_id))
            if task_id == 'T1':
                started_first.set()
                release_first.wait(timeout=2.0)
            executed.append(('done', task_id))

        node._execute_navigate_to = fake_nav

        t0 = time.monotonic()
        for tid in ('T1', 'T2', 'T3'):
            msg = String()
            msg.data = json.dumps({
                'plan_id': 'p1',
                'task_id': tid,
                'robot': 'b1z1_1',
                'required_skills': ['navigate_to'],
                'args': {'location': 'Packing_Station'},
            })
            node._subtask_callback(msg)
        enqueue_elapsed = time.monotonic() - t0

        assert enqueue_elapsed < 0.2
        assert started_first.wait(timeout=2.0)
        # While T1 is blocked, T2 and T3 must still be queued, not started.
        time.sleep(0.05)
        assert executed == [('start', 'T1')]

        release_first.set()
        node._robot_queues['b1z1_1'].join()
        assert executed == [
            ('start', 'T1'), ('done', 'T1'),
            ('start', 'T2'), ('done', 'T2'),
            ('start', 'T3'), ('done', 'T3'),
        ]
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_ensure_aligned_enforces_min_reach_m():
    """Verify targets closer than prof.min_reach_m are rejected after alignment."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        node._profiles['b1z1_1'].fine_align_pulses = False
        node._send_nav_goal = MagicMock(return_value=(True, ''))
        # Robot is at (1.0, 2.0, yaw=0); place target only 0.28m ahead (< min_reach_m=0.40).
        ok, err = node._ensure_aligned('b1z1_1', 1.28, 2.0, 'T_close', 0.85, 0.73, tight=True)
        assert not ok
        assert 'Alignment outside manipulation window' in err
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_unmanaged_mobile_robot_prefix_ignored():
    """Verify mobile_robot_* subtasks are ignored unless configured in robot_instances."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        feedbacks = []
        node._publish_feedback = lambda *a, **kw: feedbacks.append((a, kw))
        msg = String()
        msg.data = json.dumps({
            'plan_id': 'p1',
            'task_id': 'T1',
            'robot': 'mobile_robot_1',
            'required_skills': ['navigate_to'],
            'args': {'location': 'Packing_Station'},
        })
        node._subtask_callback(msg)
        assert feedbacks == []
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_b2_cargo_nav_only_profile_rejects_manipulation():
    """Verify b2_cargo skips MoveIt/scene setup and fails pick/place as unsupported_skill."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        assert 'b2_cargo_1' in node._nav_clients
        assert 'b2_cargo_1' in node._cmd_vel_pubs
        assert 'b2_cargo_1' not in node._moveit_clients
        assert 'b2_cargo_1' not in node._scene_managers

        feedbacks = []
        node._publish_feedback = lambda *a, **kw: feedbacks.append((a, kw))
        for skill in ('pick', 'place'):
            node._handle_subtask({
                'plan_id': 'p1',
                'task_id': f'T_{skill}',
                'robot': 'b2_cargo_1',
                'required_skills': [skill],
                'args': {'object': 'small_box_1', 'location': 'Packing_Station'},
            })

        assert len(feedbacks) == 2
        for _, kw in feedbacks:
            assert kw['status'] == 'failed'
            assert kw['stage'] == 'unsupported_skill'
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_b2_cargo_subtask_queue_executes_navigate_to():
    """Verify navigate_to tasks for b2_cargo_1 flow through its dedicated worker queue."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        calls = []
        node._execute_navigate_to = (
            lambda plan_id, task_id, robot, args: calls.append((plan_id, task_id, robot, args))
        )
        msg = String()
        msg.data = json.dumps({
            'plan_id': 'p2',
            'task_id': 'T_nav',
            'robot': 'b2_cargo_1',
            'required_skills': ['navigate_to'],
            'args': {'location': 'Packing_Station'},
        })
        node._subtask_callback(msg)
        node._robot_queues['b2_cargo_1'].join()
        assert calls == [('p2', 'T_nav', 'b2_cargo_1', {'location': 'Packing_Station'})]
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_execute_place_into_b2_cargo_aims_at_crate_center():
    """Verify placing onto b2_cargo aims at cargo_rack center instead of clamping to 0.72."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        node._pose_registry['b2_cargo'] = (1.84, 2.0, 0.58, (0.0, 0.0, 0.0, 1.0))
        node._pose_registry['Packing_Station'] = (1.90, 2.0, 0.0, (0.0, 0.0, 0.0, 1.0))
        node._lookup_frame_in_map = MagicMock(
            return_value=(1.82, 2.0, 0.668, (0.0, 0.0, 0.0, 1.0))
        )
        align_calls = []
        node._ensure_aligned = (
            lambda robot, tx, ty, tid, max_d, pref_d, tight=True, **_kw:
            align_calls.append((tid, pref_d, tight)) or (True, '')
        )
        recorded_poses = {}

        def fake_move_pose(robot, pose_stamped, label, **kwargs):
            recorded_poses[label] = pose_stamped
            return True

        node._move_arm_to_pose = fake_move_pose
        node._open_gripper = MagicMock(return_value=True)
        node._move_arm_state = MagicMock(return_value=True)
        feedbacks = []
        node._publish_feedback = lambda *a, **kw: feedbacks.append((a, kw))

        node._execute_place(
            'p1', 'T3', 'b1z1_1', {'object': 'tall_box', 'location': 'b2_cargo'}
        )

        assert align_calls == [('T3', 0.80, True)]
        place_pt = recorded_poses['T3_place_descend'].pose.position
        assert math.isclose(place_pt.x, 0.795, abs_tol=1e-6)
        assert math.isclose(place_pt.y, 0.028, abs_tol=1e-6)
        assert math.isclose(place_pt.z, 0.252, abs_tol=1e-6)
        assert feedbacks[-1][1]['status'] == 'success'

        # Large fixtures still clamp to place_drop_standoff (0.72 m).
        node._execute_place(
            'p1', 'T_pack', 'b1z1_1', {'object': 'tall_box', 'location': 'Packing_Station'}
        )
        pack_pt = recorded_poses['T_pack_place_descend'].pose.position
        assert math.isclose(pack_pt.x, 0.72, abs_tol=1e-6)

        assert node._is_inside_cargo_robot(1.82, 2.0) is True
        assert node._is_inside_cargo_robot(5.0, 5.0) is False
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_execute_pick_from_b2_cargo_raises_grasp_clearance_and_pitch():
    """Verify picking out of b2_cargo raises grasp Z clearance and wrist pitch."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        node._pose_registry['b2_cargo'] = (1.82, 2.0, 0.58, (0.0, 0.0, 0.0, 1.0))
        node._pose_registry['tall_box'] = (1.82, 2.0, 0.735, (0.0, 0.0, 0.0, 1.0))
        align_calls = []
        node._ensure_aligned = (
            lambda robot, tx, ty, tid, max_d, pref_d, tight=True, **_kw:
            align_calls.append((tid, pref_d, tight)) or (True, '')
        )
        recorded_poses = {}

        def fake_move_pose(robot, pose_stamped, label, **kwargs):
            recorded_poses[label] = pose_stamped
            return True

        node._open_gripper = MagicMock(return_value=True)
        node._move_arm_state = MagicMock(return_value=True)
        node._move_arm_to_pose = fake_move_pose
        node._attach_kinematic_object = MagicMock(return_value=None)
        node._close_gripper = MagicMock(return_value=True)
        node._confirm_object_z = MagicMock(return_value=0.90)
        feedbacks = []
        node._publish_feedback = lambda *a, **kw: feedbacks.append((a, kw))

        node._execute_pick('p1', 'T5', 'b1z1_1', {'object': 'tall_box'})

        assert align_calls == [('T5', 0.80, True)]
        grasp_pt = recorded_poses['T5_grasp'].pose.position
        lift_pt = recorded_poses['T5_lift'].pose.position
        assert math.isclose(grasp_pt.z, 0.230, abs_tol=1e-6)
        assert math.isclose(lift_pt.z, 0.355, abs_tol=1e-6)
        assert math.isclose(lift_pt.x, 0.760, abs_tol=1e-6)
        assert feedbacks[-1][1]['status'] == 'success'
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_bcr_arm_profile_and_rejects_navigate_to():
    """Verify bcr_arm profile config and unsupported_skill rejection for navigate_to."""
    from robot_controllers.geometry_utils import z_approach_quat_tuple

    cfg = _load_config()
    assert 'bcr_arm' in cfg['robot_profiles']
    assert cfg['robot_instances']['bcr_arm_1'] == 'bcr_arm'
    assert cfg['robot_profiles']['bcr_arm']['supports_navigation'] is False
    assert cfg['robot_profiles']['bcr_arm']['supports_manipulation'] is True
    assert cfg['robot_profiles']['bcr_arm']['manipulation']['tcp_approach_axis'] == 'z'

    for yaw_val, pitch_val in (
        (0.0, 0.0),
        (0.0, 0.314),
        (math.pi, 0.314),
        (math.pi / 2.0, math.pi / 2.0),
    ):
        qx, qy, qz, qw = z_approach_quat_tuple(yaw_val, pitch_val)
        assert math.isclose(qx * qx + qy * qy + qz * qz + qw * qw, 1.0, abs_tol=1e-6)
        r02 = 2.0 * (qx * qz + qw * qy)
        r12 = 2.0 * (qy * qz - qw * qx)
        r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
        r01 = 2.0 * (qx * qy - qw * qz)
        r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
        r21 = 2.0 * (qy * qz + qw * qx)
        cy, sy = math.cos(yaw_val), math.sin(yaw_val)
        ca, sa = math.cos(pitch_val), math.sin(pitch_val)
        assert math.isclose(r02, cy * ca, abs_tol=1e-6)
        assert math.isclose(r12, sy * ca, abs_tol=1e-6)
        assert math.isclose(r22, -sa, abs_tol=1e-6)
        assert math.isclose(r01, cy * sa, abs_tol=1e-6)
        assert math.isclose(r11, sy * sa, abs_tol=1e-6)
        assert math.isclose(r21, ca, abs_tol=1e-6)

    rclpy.init()
    node = _init_node_with_poses()
    try:
        assert 'bcr_arm_1' in node._moveit_clients
        assert 'bcr_arm_1' not in node._nav_clients
        assert 'bcr_arm_1' not in node._cmd_vel_pubs

        feedbacks = []
        node._publish_feedback = lambda *a, **kw: feedbacks.append((a, kw))
        node._handle_subtask({
            'plan_id': 'p_arm',
            'task_id': 'T_nav',
            'robot': 'bcr_arm_1',
            'required_skills': ['navigate_to'],
            'args': {'location': 'Packing_Station'},
        })
        assert len(feedbacks) == 1
        assert feedbacks[0][1]['status'] == 'failed'
        assert feedbacks[0][1]['stage'] == 'unsupported_skill'
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_bcr_arm_stationary_reachability_and_pick_place():
    """Verify 360-deg stationary reachability check and mocked pick/place on bcr_arm_1."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        psm = MagicMock()
        psm.add_box.return_value = True
        psm.add_collision_objects.return_value = True
        psm.attach_object.return_value = True
        psm.detach_object.return_value = True
        psm.remove_object.return_value = True
        psm.remove_objects.return_value = True
        node._scene_managers['bcr_arm_1'] = psm
        node._gz_attach_pubs['bcr_arm_1'] = MagicMock()
        node._gz_attach_pubs['bcr_arm_1'].publish.return_value = True
        node._gz_detach_pubs['bcr_arm_1'] = MagicMock()
        node._gz_detach_pubs['bcr_arm_1'].publish.return_value = True
        node._joint_positions['bcr_arm_1'].update({f'joint{i}': 0.0 for i in range(1, 8)})

        # Stationary base at (1.75, 13.08, 0.55) via TF2
        node._lookup_frame_in_map = MagicMock(
            return_value=(1.75, 13.08, 0.55, (0.0, 0.0, 0.0, 1.0))
        )

        # Target behind base (-X direction in base_link, 0.55 m away) must be reachable!
        ok_rear, err_rear = node._ensure_aligned('bcr_arm_1', 1.20, 13.08, 'T_pick', 0.92, 0.72)
        assert ok_rear, err_rear

        # Target 1.50 m away must be rejected as out of reach.
        ok_far, err_far = node._ensure_aligned('bcr_arm_1', 3.25, 13.08, 'T_far', 0.92, 0.72)
        assert not ok_far
        assert 'reachability window' in err_far

        # Mocked pick & place execution
        node._pose_registry['graspable_box'] = (1.20, 13.08, 0.945, (0.0, 0.0, 0.0, 1.0))
        node._pose_registry['Packing_Station'] = (0.934, 13.08, 0.0, (0.0, 0.0, 0.0, 1.0))
        node._open_gripper = MagicMock(return_value=True)
        node._close_gripper = MagicMock(return_value=True)
        node._move_arm_state = MagicMock(return_value=True)
        recorded = {}

        def fake_move_pose(robot, ps, label, **kwargs):
            recorded[label] = ps
            return True

        node._move_arm_to_pose = fake_move_pose
        node._attach_kinematic_object = MagicMock(return_value=None)
        node._confirm_object_z = MagicMock(return_value=1.10)
        feedbacks = []
        node._publish_feedback = lambda *a, **kw: feedbacks.append((a, kw))

        node._execute_pick('p1', 'T1', 'bcr_arm_1', {'object': 'graspable_box'})
        assert feedbacks[-1][1]['status'] == 'success'
        assert feedbacks[-1][1]['stage'] == 'complete'
        assert recorded['T1_grasp'].pose.position.x < 0.0

        node._attached_objects['bcr_arm_1'] = 'graspable_box'
        node._execute_place(
            'p1', 'T2', 'bcr_arm_1', {'object': 'graspable_box', 'location': 'Packing_Station'}
        )
        assert feedbacks[-1][1]['status'] == 'success'
        assert feedbacks[-1][1]['stage'] == 'complete'
        assert math.hypot(
            recorded['T2_place_descend'].pose.position.x,
            recorded['T2_place_descend'].pose.position.y,
        ) <= 0.721
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_sdf_scene_loader_parses_packing_station_and_builds_collision_objects():
    """Verify SDF collider parsing for Packing_Station and batch PlanningScene diffs."""
    sim_share = get_package_share_directory('warehouse_sim')
    ps_sdf = os.path.join(sim_share, 'models', 'Packing_Station', 'model.sdf')
    specs = parse_model_sdf_collisions(ps_sdf)
    assert len(specs) == 33

    includes = parse_world_sdf_includes(os.path.join(sim_share, 'worlds', 'warehouse.sdf'))
    assert 'Packing_Station' in includes

    objs = build_world_collision_objects(
        entity_poses={'graspable_box': (1.20, 13.08, 0.945, (0.0, 0.0, 0.0, 1.0))},
        center_xy=(1.75, 13.08),
        radius_m=2.0,
        world_includes=includes,
        exclude_names=('graspable_box',),
        frame_id='map',
    )
    by_id = {o.id: o for o in objs}
    assert 'world_Packing_Station' in by_id
    assert 'world_Packing_Station.002' in by_id
    assert 'world_graspable_box' not in by_id
    assert len(by_id['world_Packing_Station'].primitives) == 33

    rclpy.init()
    node = rclpy.create_node('test_batch_psm_node')
    try:
        psm = PlanningSceneManager(node, spin_locally=False, namespace='/bcr_arm')
        sent_scenes = []
        psm.apply_scene_diff = lambda scene: sent_scenes.append(scene) or True

        assert psm.add_collision_objects(objs)
        assert 'world_Packing_Station' in psm._tracked_objects
        assert len(sent_scenes[-1].world.collision_objects) == len(objs)

        assert psm.remove_objects([o.id for o in objs])
        assert 'world_Packing_Station' not in psm._tracked_objects
        assert all(
            co.operation == CollisionObject.REMOVE
            for co in sent_scenes[-1].world.collision_objects
        )
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_unwrap_ik_solution_avoids_full_turn_spins():
    """Verify 2*pi IK unwrapping picks the branch closest to current joints."""
    current = {'joint1': 0.035, 'joint2': 0.273, 'joint3': -1.353}
    raw_ik = {'joint1': 5.85, 'joint2': -1.53, 'joint3': -4.85, 'joint4': 3.10}
    unwrapped = unwrap_ik_solution(raw_ik, current)
    assert math.isclose(unwrapped['joint1'], 5.85 - 2.0 * math.pi, abs_tol=1e-9)
    assert math.isclose(unwrapped['joint3'], -4.85 + 2.0 * math.pi, abs_tol=1e-9)
    assert math.isclose(unwrapped['joint2'], -1.53, abs_tol=1e-9)
    assert math.isclose(unwrapped['joint4'], 3.10, abs_tol=1e-9)


def test_husky_a200_nav_only_profile_rejects_manipulation_and_queues_nav():
    """Verify husky_a200_1 skips MoveIt, queues navigate_to, and rejects pick/place."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        assert 'husky_a200_1' in node._nav_clients
        assert 'husky_a200_1' in node._cmd_vel_pubs
        assert 'husky_a200_1' not in node._moveit_clients
        assert 'husky_a200_1' not in node._scene_managers

        feedbacks = []
        node._publish_feedback = lambda *a, **kw: feedbacks.append((a, kw))
        for skill in ('pick', 'place'):
            node._handle_subtask({
                'plan_id': 'p_husky',
                'task_id': f'T_{skill}',
                'robot': 'husky_a200_1',
                'required_skills': [skill],
                'args': {'object': 'small_box_1', 'location': 'Packing_Station'},
            })

        assert len(feedbacks) == 2
        for _, kw in feedbacks:
            assert kw['status'] == 'failed'
            assert kw['stage'] == 'unsupported_skill'

        calls = []
        node._execute_navigate_to = (
            lambda plan_id, task_id, robot, args: calls.append((plan_id, task_id, robot, args))
        )
        msg = String()
        msg.data = json.dumps({
            'plan_id': 'p_husky',
            'task_id': 'T_nav',
            'robot': 'husky_a200_1',
            'required_skills': ['navigate_to'],
            'args': {'location': 'Packing_Station'},
        })
        node._subtask_callback(msg)
        node._robot_queues['husky_a200_1'].join()
        assert calls == [('p_husky', 'T_nav', 'husky_a200_1', {'location': 'Packing_Station'})]
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_sdf_scene_loader_excludes_husky_a200_model():
    """Verify build_world_collision_objects excludes Husky a200_0001 from static colliders."""
    sim_share = get_package_share_directory('warehouse_sim')
    includes = parse_world_sdf_includes(os.path.join(sim_share, 'worlds', 'warehouse.sdf'))
    objs = build_world_collision_objects(
        entity_poses={
            'a200_0001': (1.75, 13.08, 0.15, (0.0, 0.0, 0.0, 1.0)),
            'Packing_Station': (0.934, 13.08, 0.0, (0.0, 0.0, 0.0, 1.0)),
        },
        center_xy=(1.75, 13.08),
        radius_m=2.0,
        world_includes=includes,
        frame_id='map',
    )
    by_id = {o.id: o for o in objs}
    assert 'world_a200_0001' not in by_id
    assert 'world_Packing_Station' in by_id


def test_husky_a200_cargo_pose_alias_and_top_plate_surface_z():
    """Verify husky_a200_1 resolves to a200_0001 and uses top_plate cargo surface Z."""
    rclpy.init()
    husky_pose = (2.0, 16.0, 0.132, (0.0, 0.0, 0.0, 1.0))
    node = _init_node_with_poses()
    try:
        node._pose_registry['a200_0001'] = husky_pose
        assert node._profiles['husky_a200_1'].cargo_surface_z_offset == pytest.approx(0.252)
        assert node._profiles['b2_cargo_1'].cargo_surface_z_offset == pytest.approx(0.110)

        assert node._resolve_target_pose('husky_a200_1') == husky_pose

        for target_name in ('husky_a200_1', 'a200_0001'):
            lx, ly, surf_z, is_cargo = node._resolve_place_target(target_name, husky_pose)
            assert lx == pytest.approx(2.0)
            assert ly == pytest.approx(16.0)
            assert surf_z == pytest.approx(0.132 + 0.252)
            assert is_cargo is True
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_place_surface_z_is_relative_to_the_fixtures_floor():
    """Verify fixture_surface_z is added to the floor the fixture stands on (ground/mezzanine)."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        assert node._nav_layers is not None
        ground_pedestal = (-15.3, 0.87, 0.35, (0.0, 0.0, 0.0, 1.0))
        mezz_pedestal = (-24.0, 20.0, 5.43, (0.0, 0.0, 0.0, 1.0))
        _, _, ground_z, _ = node._resolve_place_target('test_pedestal_1', ground_pedestal)
        _, _, mezz_z, _ = node._resolve_place_target('test_pedestal_10', mezz_pedestal)
        assert ground_z == pytest.approx(0.700)
        assert mezz_z == pytest.approx(5.0762 + 0.700)
        conveyor = (-4.50, 11.00, 0.0, (0.0, 0.0, 0.0, 1.0))
        assert node._resolve_place_target('conveyor_belt', conveyor)[2] == pytest.approx(0.505)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_ensure_aligned_accepts_immediately_when_moveit_ik_reachable():
    """Verify MoveIt IK skips Nav2 and pulses even outside legacy rigid heuristic."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        # horiz=0.947m and lateral by=0.18m would both fail legacy heuristic, but IK succeeds.
        node._pose_registry['b1z1'] = (1.0, 2.0, 0.56, (0.0, 0.0, 0.0, 1.0))
        nav_mock = MagicMock(return_value=(True, ''))
        pulse_mock = MagicMock()
        node._send_nav_goal = nav_mock
        node._drive_pulse = pulse_mock

        ok, err = node._ensure_aligned(
            'b1z1_1',
            1.93,
            2.18,
            'T_ik_ok',
            0.85,
            0.80,
            tight=True,
            reachability_fn=lambda: True,
        )
        assert ok, err
        assert nav_mock.call_count == 0
        assert pulse_mock.call_count == 0
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_ensure_aligned_tries_other_standoffs_after_blocked_goal():
    """A blocked alignment goal is marked and another standoff is asked for (bounded)."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        node._pose_registry['b1z1'] = (1.0, 16.0, 0.56, (0.0, 0.0, 0.0, 1.0))
        node._occ_map = None
        goals = iter([(3.3, 15.05, 1.57), (3.3, 16.95, -1.57), (3.3, 16.95, -1.57)])
        seen_forbidden = []

        def fake_goal(robot, *args, **kwargs):
            seen_forbidden.append(list(node._blocked_goals.get(robot, [])))
            return next(goals)

        nav_calls = []

        def fake_nav(robot, gx, gy, gyaw, tid, **kwargs):
            nav_calls.append((gx, gy, kwargs.get('progress_timeout_sec')))
            if len(nav_calls) == 1:
                return False, 'No progress; goal looks blocked.'
            q = yaw_to_quaternion(gyaw)
            node._pose_registry['b1z1'] = (gx, gy, 0.56, (q.x, q.y, q.z, q.w))
            return True, ''

        node._compute_nav_goal = fake_goal
        node._send_nav_goal = fake_nav
        node._drive_pulse = MagicMock()
        node._sim_sleep = lambda _s: None
        node._ensure_aligned('b1z1_1', 3.30, 16.0, 'T_retry', 0.85, 0.80,
                             reachability_fn=lambda: True)
        assert len(nav_calls) == 2
        assert nav_calls[0][2] == node._NAV_PROGRESS_WINDOW_S
        assert seen_forbidden[0] == [] and seen_forbidden[1][0][:2] == (3.3, 15.05)
        assert 'b1z1_1' not in node._blocked_goals      # cleared afterwards

        # Same goal offered again: stop instead of looping.
        goals = iter([(3.3, 15.05, 1.57), (3.3, 15.1, 1.57)])
        node._pose_registry['b1z1'] = (1.0, 16.0, 0.56, (0.0, 0.0, 0.0, 1.0))
        nav_calls.clear()
        node._send_nav_goal = MagicMock(return_value=(False, 'blocked'))
        ok, err = node._ensure_aligned('b1z1_1', 3.30, 16.0, 'T_retry2', 0.85, 0.80,
                                       reachability_fn=lambda: True)
        assert not ok and 'blocked' in err
        assert node._send_nav_goal.call_count == 1
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_fine_align_pulse_guard_stops_driving_into_another_robot():
    rclpy.init()
    node = _init_node_with_poses()
    try:
        node._pose_registry['b1z1'] = (0.0, 0.0, 0.56, (0.0, 0.0, 0.0, 1.0))
        others = [k for k in node._profiles if k != 'b1z1_1']
        assert others
        prof = node._profiles[others[0]]
        node._get_robot_pose = lambda r: (
            (0.0, 0.0, 0.56, (0.0, 0.0, 0.0, 1.0)) if r == 'b1z1_1'
            else (0.9, 0.0, 0.2, (0.0, 0.0, 0.0, 1.0)) if r == others[0] else None)
        assert prof is not None
        assert node._pulse_hits_robot('b1z1_1', 0.22, 0.0, 1.0)        # forward, toward it
        assert not node._pulse_hits_robot('b1z1_1', -0.12, 0.0, 1.0)   # backing away is fine
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_ensure_aligned_repositions_out_of_cargo_bumper_cone_to_broadside():
    """Verify robot in cargo bumper cone uses Nav2 to move to broadside, then skips pulses."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        cargo_pose = (3.30, 16.0, 0.132, (0.0, 0.0, 0.0, 1.0))
        # Robot starts directly behind Husky rear bumper at x=2.35 (horiz=0.95).
        node._pose_registry['b1z1'] = (2.35, 16.0, 0.56, (0.0, 0.0, 0.0, 1.0))
        node._occ_map = None

        nav_calls = []

        def fake_nav(robot, gx, gy, gyaw, tid, **kwargs):
            nav_calls.append((gx, gy, gyaw, tid))
            # Teleport robot to commanded broadside pose facing Husky.
            q = yaw_to_quaternion(gyaw)
            node._pose_registry['b1z1'] = (gx, gy, 0.56, (q.x, q.y, q.z, q.w))
            return True, ''

        ik_results = iter([False, True])
        pulse_mock = MagicMock()
        node._send_nav_goal = fake_nav
        node._drive_pulse = pulse_mock
        node._sim_sleep = lambda _s: None

        broadside = node._cargo_broadside_angles(cargo_pose, node._pose_registry['b1z1'])
        ok, err = node._ensure_aligned(
            'b1z1_1',
            3.30,
            16.0,
            'T_broadside',
            0.85,
            0.80,
            tight=True,
            preferred_approach_angles=broadside,
            cargo_pose=cargo_pose,
            reachability_fn=lambda: next(ik_results, True),
            nav_standoff=0.95,
        )
        assert ok, err
        assert len(nav_calls) == 1
        assert abs(nav_calls[0][1] - 16.0) == pytest.approx(0.95, abs=1e-3)
        assert pulse_mock.call_count == 0
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_execute_navigate_to_husky_uses_broadside_95cm_standoff():
    """Verify navigate_to husky_a200_1 targets 0.95m broadside rather than 0.73m."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        node._pose_registry['a200_0001'] = (2.0, 16.0, 0.132, (0.0, 0.0, 0.0, 1.0))
        node._pose_registry['b1z1'] = (0.5, 14.5, 0.56, (0.0, 0.0, 0.0, 1.0))
        node._occ_map = None

        nav_calls = []
        node._send_nav_goal = (
            lambda robot, gx, gy, gyaw, tid: nav_calls.append((gx, gy, gyaw, tid)) or (True, '')
        )
        node._publish_feedback = lambda *a, **kw: None

        node._execute_navigate_to('p', 't_nav', 'b1z1_1', {'location': 'husky_a200_1'})
        assert len(nav_calls) == 1
        gx, gy, _, _ = nav_calls[0]
        assert gx == pytest.approx(2.0, abs=1e-3)
        assert gy == pytest.approx(15.05, abs=1e-3)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_ensure_aligned_detects_stall_and_aborts_pulse_loop():
    """Verify 3 forward pulses without progress stop early without a cross-robot Nav2 detour."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        q_face = yaw_to_quaternion(0.0)
        node._pose_registry['b1z1'] = (2.32, 16.0, 0.56, (q_face.x, q_face.y, q_face.z, q_face.w))
        node._occ_map = None
        node._profiles['b1z1_1'].fine_align_pulses = True

        pulses = []
        nav_calls = []

        def fake_pulse(robot, vx, wz, dur, vy=0.0):
            pulses.append((vx, wz, dur, vy))

        def fake_nav(robot, gx, gy, gyaw, tid, **kwargs):
            nav_calls.append((gx, gy, gyaw, tid))
            return True, ''

        node._drive_pulse = fake_pulse
        node._send_nav_goal = fake_nav
        node._sim_sleep = lambda _s: None

        ok, err = node._ensure_aligned(
            'b1z1_1',
            3.30,
            16.0,
            'T_stall',
            0.85,
            0.80,
            tight=True,
            preferred_approach_angles=[math.pi / 2.0, -math.pi / 2.0],
            cargo_pose=None,
            reachability_fn=lambda: False,
        )
        assert not ok
        assert 'MoveIt IK unreachable' in err
        assert len(pulses) == 3
        assert len(nav_calls) == 0
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_low_husky_top_plate_raises_wrist_pitch_for_kdl_ik():
    """Verify low targets below base_link get steeper pitch while high ones keep default."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        prof = node._profiles['b1z1_1']
        # Low Husky place: surface_z=0.384, rz=0.56 -> bz+0.022 < 0 -> pitch >= 0.50 rad.
        _, low_place, _, _, _ = node._build_place_poses(
            prof, 0.80, 0.0, rz=0.56, surface_z=0.384, large_fixture=False, is_cargo_target=True
        )
        q_low_place = low_place.pose.orientation
        sin_p_place = 2.0 * (q_low_place.w * q_low_place.y - q_low_place.z * q_low_place.x)
        assert math.asin(max(-1.0, min(1.0, sin_p_place))) == pytest.approx(0.50, abs=1e-3)

        # Low Husky pick: bz=-0.155 -> bz+grasp_z_off=-0.10 < -0.05 -> pitch >= 0.60 rad.
        _, low_pick, _ = node._build_pick_poses(prof, 0.80, 0.0, bz=-0.155, in_cargo_crate=True)
        q_low_pick = low_pick.pose.orientation
        sin_p_pick = 2.0 * (q_low_pick.w * q_low_pick.y - q_low_pick.z * q_low_pick.x)
        assert math.asin(max(-1.0, min(1.0, sin_p_pick))) == pytest.approx(0.60, abs=1e-3)

        # Elevated b2_cargo/test_pedestal pick (bz=+0.17) keeps default 0.26 rad.
        _, high_pick, _ = node._build_pick_poses(prof, 0.73, 0.0, bz=0.17, in_cargo_crate=False)
        q_high_pick = high_pick.pose.orientation
        sin_p_high = 2.0 * (q_high_pick.w * q_high_pick.y - q_high_pick.z * q_high_pick.x)
        assert math.asin(max(-1.0, min(1.0, sin_p_high))) == pytest.approx(0.26, abs=1e-3)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_moveit_client_check_ik_reachable_returns_none_when_service_unready():
    """Verify check_ik_reachable returns None when unready and chains IK seeds when ready."""
    rclpy.init()
    node = rclpy.create_node('test_ik_check_node')
    try:
        from rclpy.callback_groups import ReentrantCallbackGroup
        client = MoveItRobotClient(node, 'b1z1', lambda f, t: True, ReentrantCallbackGroup())
        client._ik_client = MagicMock()
        client._ik_client.service_is_ready.return_value = False

        p1 = PoseStamped()
        p2 = PoseStamped()
        assert client.check_ik_reachable('z1_arm', 'b1z1_gripper_tcp', [p1, p2], {}) is None

        client._ik_client.service_is_ready.return_value = True
        recorded_seeds = []

        def fake_compute_ik(group, link, pose, cur, seed_overrides=None, **_kw):
            recorded_seeds.append(seed_overrides)
            return {'joint1': 0.1 * len(recorded_seeds)}

        client.compute_ik = fake_compute_ik
        assert client.check_ik_reachable(
            'z1_arm', 'b1z1_gripper_tcp', [p1, p2], {'joint1': 0.0}, seed_overrides={'joint1': 0.5}
        ) is True
        assert recorded_seeds == [{'joint1': 0.5}, {'joint1': 0.1}]
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_husky_ur5e_profile_namespaced_tf_and_pick_place():
    """Verify husky_ur5e_1 profile, namespaced TF buffer, gripper attach pos, and pick/place."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        prof = node._profiles['husky_ur5e_1']
        assert prof.namespace == '/a200_0000'
        assert prof.gazebo_model_name == 'a200_0000'
        assert prof.base_frame == 'base_link'
        assert prof.tcp_frame == 'arm_0_gripper_grasp_tcp'
        assert prof.use_namespaced_tf is True
        assert prof.cmd_vel_stamped is True
        assert prof.joint_states_topic == '/a200_0000/platform/joint_states'
        assert prof.gripper_action_name == 'arm_0_gripper_controller/gripper_cmd'
        assert math.isclose(prof.gripper_attach_position, 0.35)
        assert prof.use_kinematic_attach is True
        assert 'husky_ur5e_1' in node._robot_tf_buffers

        # Per-robot TF buffer resolution isolates /a200_0000/tf from global /tf.
        from geometry_msgs.msg import TransformStamped
        from tf2_msgs.msg import TFMessage

        t_msg = TFMessage()
        tf_item = TransformStamped()
        tf_item.header.frame_id = 'map'
        tf_item.child_frame_id = 'arm_0_gripper_grasp_tcp'
        tf_item.transform.translation.x = 1.25
        tf_item.transform.translation.y = -2.50
        tf_item.transform.translation.z = 0.775     # 4.5 cm above the box: a real grasp
        tf_item.transform.rotation.w = 1.0
        t_msg.transforms.append(tf_item)
        node._ingest_tf(node._robot_tf_buffers['husky_ur5e_1'], t_msg, static=True)

        tcp_world = node._get_tcp_world_pose('husky_ur5e_1')
        assert tcp_world is not None
        assert math.isclose(tcp_world[0], 1.25, abs_tol=1e-6)
        assert math.isclose(tcp_world[1], -2.50, abs_tol=1e-6)
        assert math.isclose(tcp_world[2], 0.775, abs_tol=1e-6)

        # Stamped cmd_vel publisher emits TwistStamped for Clearpath twist_mux.
        from geometry_msgs.msg import TwistStamped

        pub_spy = MagicMock()
        node._cmd_vel_pubs['husky_ur5e_1'] = pub_spy
        node._publish_cmd_vel('husky_ur5e_1', vx=0.25, wz=0.1)
        sent_vel = pub_spy.publish.call_args[0][0]
        assert isinstance(sent_vel, TwistStamped)
        assert sent_vel.header.frame_id == 'base_link'
        assert math.isclose(sent_vel.twist.linear.x, 0.25, abs_tol=1e-6)

        # Gripper command uses gripper_attach_position when for_attach=True.
        gripper_cmds = []
        node._moveit_clients['husky_ur5e_1'].move_gripper_command = (
            lambda pos, effort, label, **kw: gripper_cmds.append((pos, effort, label)) or True
        )
        node._sim_sleep = lambda _s: None
        assert node._close_gripper('husky_ur5e_1', 'attach_close', for_attach=True)
        assert node._close_gripper('husky_ur5e_1', 'full_close', for_attach=False)
        assert math.isclose(gripper_cmds[0][0], 0.35, abs_tol=1e-6)
        assert math.isclose(gripper_cmds[1][0], 0.80, abs_tol=1e-6)

        # Fingers stopped on the box short of 0.35 (goal never finishes): a grasp.
        node._moveit_clients['husky_ur5e_1'].move_gripper_command = (
            lambda pos, effort, label, **kw: None
        )
        knuckle = 'arm_0_gripper_robotiq_85_left_knuckle_joint'
        node._get_joint_positions = lambda r: {knuckle: 0.313}
        assert node._close_gripper('husky_ur5e_1', 'stalled_close', for_attach=True)
        node._get_joint_positions = lambda r: {knuckle: 0.02}       # closed on nothing
        assert not node._close_gripper('husky_ur5e_1', 'empty_close', for_attach=True)
        del node._get_joint_positions
        node._moveit_clients['husky_ur5e_1'].move_gripper_command = (
            lambda pos, effort, label, **kw: True
        )

        # Mocked pick & place with DynamicAttachSystem + MoveIt scene manager.
        psm = MagicMock()
        psm.add_box.return_value = True
        psm.add_collision_objects.return_value = True
        psm.attach_object.return_value = True
        psm.detach_object.return_value = True
        psm.remove_object.return_value = True
        psm.remove_objects.return_value = True
        node._scene_managers['husky_ur5e_1'] = psm
        node._gz_attach_pubs['husky_ur5e_1'] = MagicMock()
        node._gz_attach_pubs['husky_ur5e_1'].publish.return_value = True
        node._gz_detach_pubs['husky_ur5e_1'] = MagicMock()
        node._gz_detach_pubs['husky_ur5e_1'].publish.return_value = True
        node._joint_positions['husky_ur5e_1'].update({
            'arm_0_shoulder_pan_joint': 0.0,
            'arm_0_shoulder_lift_joint': -1.5707,
            'arm_0_elbow_joint': 1.5707,
            'arm_0_wrist_1_joint': -1.5707,
            'arm_0_wrist_2_joint': -1.5707,
            'arm_0_wrist_3_joint': 0.0,
        })
        node._pose_registry['a200_0000'] = (0.40, -2.50, 0.15, (0.0, 0.0, 0.0, 1.0))
        node._pose_registry['graspable_box'] = (1.25, -2.50, 0.73, (0.0, 0.0, 0.0, 1.0))
        node._pose_registry['Packing_Station'] = (2.05, -2.50, 0.0, (0.0, 0.0, 0.0, 1.0))
        node._ensure_aligned = MagicMock(return_value=(True, ''))
        node._move_arm_state = MagicMock(return_value=True)
        node._move_arm_to_pose = MagicMock(return_value=True)
        node._open_gripper = MagicMock(return_value=True)
        node._confirm_object_z = MagicMock(return_value=0.95)
        feedbacks = []
        node._publish_feedback = lambda *a, **kw: feedbacks.append((a, kw))

        node._execute_pick('p_ur5e', 'T1', 'husky_ur5e_1', {'object': 'graspable_box'})
        assert feedbacks[-1][1]['status'] == 'success'
        assert node._attached_objects['husky_ur5e_1'] == 'graspable_box'
        psm.attach_object.assert_called_once_with(
            'graspable_box', link_name='arm_0_gripper_grasp_tcp'
        )
        assert node._gz_attach_pubs['husky_ur5e_1'].publish.called

        node._pose_registry['graspable_box'] = (2.05, -2.50, 0.96, (0.0, 0.0, 0.0, 1.0))
        node._execute_place(
            'p_ur5e', 'T2', 'husky_ur5e_1',
            {'object': 'graspable_box', 'location': 'Packing_Station'},
        )
        assert feedbacks[-1][1]['status'] == 'success'
        assert node._attached_objects['husky_ur5e_1'] is None
        psm.detach_object.assert_called_once_with(
            'graspable_box', link_name='arm_0_gripper_grasp_tcp'
        )
        assert node._gz_detach_pubs['husky_ur5e_1'].publish.called
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_place_on_conveyor_belt_clamps_to_belt_surface_not_floor():
    """Verify short-parked conveyor_belt drop poses clamp onto belt_surface rather than floor."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        prof = node._profiles['husky_ur5e_1']
        conveyor_pose = (-4.50, 11.00, 0.0, (0.0, 0.0, 0.0, 1.0))
        robot_pose = (-4.35, 9.95, 0.15, yaw_quat_tuple(1.81))
        bx_raw, by_raw, _ = transform_world_to_base(
            conveyor_pose[0], conveyor_pose[1], 0.505, robot_pose[:3], robot_pose[3]
        )
        _, place_pose, _, (bx, by, bz), _ = node._build_place_poses(
            prof, bx_raw, by_raw, rz=robot_pose[2], surface_z=0.505,
            large_fixture=True, is_cargo_target=False,
            location_name='conveyor_belt', fixture_pose=conveyor_pose, robot_pose=robot_pose,
        )
        drop_wx, drop_wy, _ = transform_base_to_world(
            bx, by, bz, robot_pose[:3], robot_pose[3]
        )
        assert -6.90 <= drop_wx <= -2.10
        assert 10.87 - 1e-4 <= drop_wy <= 11.13 + 1e-4
        assert place_pose.pose.position.x > 0.75
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_check_place_ik_rejects_short_parked_conveyor_pose_and_triggers_alignment():
    """Verify short-parked conveyor placement triggers forward pulses instead of skipping."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        psm = MagicMock()
        psm.add_box.return_value = True
        psm.add_collision_objects.return_value = True
        psm.detach_object.return_value = True
        psm.remove_object.return_value = True
        psm.remove_objects.return_value = True
        node._scene_managers['husky_ur5e_1'] = psm
        node._gz_detach_pubs['husky_ur5e_1'] = MagicMock()
        node._gz_detach_pubs['husky_ur5e_1'].publish.return_value = True

        node._pose_registry['conveyor_belt'] = (-4.50, 11.00, 0.0, (0.0, 0.0, 0.0, 1.0))
        node._pose_registry['a200_0000'] = (-4.35, 9.90, 0.15, yaw_quat_tuple(math.pi / 2.0))
        node._pose_registry['test_block_4'] = (-4.35, 10.88, 0.535, (0.0, 0.0, 0.0, 1.0))
        node._attached_objects['husky_ur5e_1'] = 'test_block_4'

        ik_calls = []

        def fake_check_ik(robot, poses):
            ik_calls.append(poses[1].pose.position.x)
            return True

        pulses = []

        def fake_pulse(robot, vx, wz, dur, vy=0.0):
            pulses.append((vx, vy, wz, dur))
            rx, ry, rz, rq = node._pose_registry['a200_0000']
            step = vx * dur if vx < 0.0 else max(vx, 0.15) * dur
            node._pose_registry['a200_0000'] = (rx, ry + step, rz, rq)

        recorded_drop = {}

        def fake_move_pose(robot, ps, label, **kwargs):
            if label == 'T4_place_descend':        # robot pose at place time
                rob = node._pose_registry['a200_0000']
                pt = ps.pose.position
                recorded_drop['xy'] = transform_base_to_world(pt.x, pt.y, pt.z, rob[:3], rob[3])
            return True

        node._check_poses_ik = fake_check_ik
        node._drive_pulse = fake_pulse
        node._send_nav_goal = MagicMock(return_value=(True, ''))
        node._sim_sleep = lambda _s: None
        node._move_arm_to_pose = fake_move_pose
        node._open_gripper = MagicMock(return_value=True)
        node._move_arm_state = MagicMock(return_value=True)
        feedbacks = []
        node._publish_feedback = lambda *a, **kw: feedbacks.append((a, kw))

        node._execute_place(
            'p_conv', 'T4', 'husky_ur5e_1',
            {'object': 'test_block_4', 'location': 'conveyor_belt'},
        )

        # Initial pose at y=9.90 is beyond max_reach_m to belt (y=10.87), so pulses must run.
        assert len(pulses) >= 1
        assert len(ik_calls) >= 1
        assert feedbacks[-1][1]['status'] == 'success'

        _, wy, _ = recorded_drop['xy']
        assert 10.87 - 1e-4 <= wy <= 11.13 + 1e-4
        assert pulses[-1][0] < 0.0                    # backed out after the place
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_place_at_conveyor_end_verifies_against_surface_drop_point():
    """Verify post-place verification uses resolved surface drop spot on 5 m conveyor."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        psm = MagicMock()
        psm.add_box.return_value = True
        psm.add_collision_objects.return_value = True
        psm.detach_object.return_value = True
        psm.remove_object.return_value = True
        psm.remove_objects.return_value = True
        node._scene_managers['husky_ur5e_1'] = psm
        node._gz_detach_pubs['husky_ur5e_1'] = MagicMock()
        node._gz_detach_pubs['husky_ur5e_1'].publish.return_value = True

        node._pose_registry['conveyor_belt'] = (-4.50, 11.00, 0.0, (0.0, 0.0, 0.0, 1.0))
        node._pose_registry['a200_0000'] = (-6.20, 10.15, 0.15, yaw_quat_tuple(math.pi / 2.0))
        node._pose_registry['test_block_4'] = (-6.00, 10.87, 0.535, (0.0, 0.0, 0.0, 1.0))
        node._attached_objects['husky_ur5e_1'] = 'test_block_4'

        node._ensure_aligned = MagicMock(return_value=(True, ''))
        node._sim_sleep = lambda _s: None
        node._move_arm_to_pose = MagicMock(return_value=True)
        node._open_gripper = MagicMock(return_value=True)
        node._move_arm_state = MagicMock(return_value=True)
        feedbacks = []
        node._publish_feedback = lambda *a, **kw: feedbacks.append((a, kw))

        node._execute_place(
            'p_conv_end', 'T4', 'husky_ur5e_1',
            {'object': 'test_block_4', 'location': 'conveyor_belt'},
        )
        assert feedbacks[-1][1]['status'] == 'success'
        assert feedbacks[-1][1]['stage'] == 'complete'
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_parallel_navigate_to_conveyor_belt_deconflicts_husky_and_b1z1():
    """Verify two robots navigating to conveyor_belt receive separated goals."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        belt_pose = (-4.50, 11.00, 0.0, (0.0, 0.0, 0.0, 1.0))
        node._pose_registry['conveyor_belt'] = belt_pose
        node._pose_registry['a200_0000'] = (
            -1.81, 0.04, 0.15, yaw_quat_tuple(math.pi / 2.0)
        )
        node._pose_registry['b1z1'] = (
            0.37, 19.22, 0.56, yaw_quat_tuple(-math.pi / 2.0)
        )

        husky_prof = node._profiles['husky_ur5e_1']
        b1z1_prof = node._profiles['b1z1_1']
        g1 = node._compute_nav_goal(
            'husky_ur5e_1',
            belt_pose[0],
            belt_pose[1],
            0.0,
            husky_prof.standoff_distance,
            location_name='conveyor_belt',
            fixture_pose=belt_pose,
            reserve=True,
        )
        g2 = node._compute_nav_goal(
            'b1z1_1',
            belt_pose[0],
            belt_pose[1],
            0.0,
            b1z1_prof.standoff_distance,
            location_name='conveyor_belt',
            fixture_pose=belt_pose,
            reserve=True,
        )

        min_sep = (
            husky_prof.robot_clearance_radius
            + b1z1_prof.robot_clearance_radius
            + node._ROBOT_SEPARATION_MARGIN_M
        )
        assert math.hypot(g1[0] - g2[0], g1[1] - g2[1]) >= min_sep - 1e-6
        if node._occ_map is not None:
            assert node._occ_map.is_world_free(
                g1[0], g1[1], husky_prof.robot_clearance_radius
            )
            assert node._occ_map.is_world_free(
                g2[0], g2[1], b1z1_prof.robot_clearance_radius
            )

        # Also verify _execute_navigate_to reserves and clears goal on exit.
        node._send_nav_goal = MagicMock(return_value=(True, ''))
        node._publish_feedback = MagicMock()
        node._execute_navigate_to(
            'p_nav', 'T7', 'b1z1_1', {'location': 'conveyor_belt'}
        )
        assert node._send_nav_goal.called
        assert 'b1z1_1' not in node._active_nav_goals
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_place_on_wide_conveyor_uses_robot_aligned_anchor_not_center():
    """Verify placing along 5 m conveyor stays in front of parked robot."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        psm = MagicMock()
        psm.add_box.return_value = True
        psm.add_collision_objects.return_value = True
        psm.detach_object.return_value = True
        psm.remove_object.return_value = True
        psm.remove_objects.return_value = True
        node._scene_managers['b1z1_1'] = psm
        node._gz_detach_pubs['b1z1_1'] = MagicMock()
        node._gz_detach_pubs['b1z1_1'].publish.return_value = True

        node._pose_registry['conveyor_belt'] = (-4.50, 11.00, 0.0, (0.0, 0.0, 0.0, 1.0))
        node._pose_registry['b1z1'] = (
            -2.90, 10.23, 0.56, yaw_quat_tuple(math.pi / 2.0)
        )
        node._pose_registry['test_block_8'] = (
            -2.90, 10.50, 0.72, (0.0, 0.0, 0.0, 1.0)
        )
        node._attached_objects['b1z1_1'] = 'test_block_8'

        send_nav = MagicMock(return_value=(True, ''))
        node._send_nav_goal = send_nav
        node._check_poses_ik = MagicMock(return_value=True)
        node._sim_sleep = lambda _s: None
        node._open_gripper = MagicMock(return_value=True)
        node._move_arm_state = MagicMock(return_value=True)

        recorded_drop = {}

        def _fake_move_arm(
            robot, pose_stamped, tag,
            vel_scale=0.3, pause_sim=0.0, cartesian=False,
        ):
            if tag == 'T8_place_descend':
                rob = node._pose_registry['b1z1']
                pt = pose_stamped.pose.position
                wx, wy, _ = transform_base_to_world(pt.x, pt.y, pt.z, rob[:3], rob[3])
                recorded_drop['xy'] = (wx, wy)
                node._pose_registry['test_block_8'] = (
                    wx, wy, 0.535, (0.0, 0.0, 0.0, 1.0)
                )
            return True

        node._move_arm_to_pose = _fake_move_arm
        feedbacks = []
        node._publish_feedback = lambda *a, **kw: feedbacks.append((a, kw))

        node._execute_place(
            'p_wide', 'T8', 'b1z1_1',
            {'object': 'test_block_8', 'location': 'conveyor_belt'},
        )

        assert not send_nav.called
        assert feedbacks[-1][1]['status'] == 'success'
        wx, wy = recorded_drop['xy']
        assert abs(wx - (-2.90)) <= 0.15
        assert 10.87 - 1e-4 <= wy <= 11.13 + 1e-4
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_husky_borderline_short_conveyor_park_pulses_into_centered_belt_band():
    """Verify borderline short Husky park pulses forward and drops in [10.93, 11.07]."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        psm = MagicMock()
        psm.add_box.return_value = True
        psm.add_collision_objects.return_value = True
        psm.detach_object.return_value = True
        psm.remove_object.return_value = True
        psm.remove_objects.return_value = True
        node._scene_managers['husky_ur5e_1'] = psm
        node._gz_detach_pubs['husky_ur5e_1'] = MagicMock()
        node._gz_detach_pubs['husky_ur5e_1'].publish.return_value = True

        node._pose_registry['conveyor_belt'] = (-4.50, 11.00, 0.0, (0.0, 0.0, 0.0, 1.0))
        # Parked at y=10.04: ex=0.11 < dist_tol(0.12), while drop at 10.93 needs 0.89m > 0.87m.
        node._pose_registry['a200_0000'] = (-4.31, 10.04, 0.15, yaw_quat_tuple(math.pi / 2.0))
        node._pose_registry['test_block_4'] = (-4.31, 10.95, 0.535, (0.0, 0.0, 0.0, 1.0))
        node._attached_objects['husky_ur5e_1'] = 'test_block_4'

        pulses = []

        def fake_pulse(robot, vx, wz, dur, vy=0.0):
            pulses.append((vx, vy, wz, dur))
            rx, ry, rz, rq = node._pose_registry['a200_0000']
            node._pose_registry['a200_0000'] = (rx, ry + vx * dur, rz, rq)

        recorded_drop = {}

        def fake_move_pose(robot, ps, label, **kwargs):
            if label == 'T4_place_descend':
                rob = node._pose_registry['a200_0000']
                pt = ps.pose.position
                wx, wy, _ = transform_base_to_world(pt.x, pt.y, pt.z, rob[:3], rob[3])
                recorded_drop['xy'] = (wx, wy)
                node._pose_registry['test_block_4'] = (
                    wx, wy, 0.535, (0.0, 0.0, 0.0, 1.0)
                )
            return True

        node._check_poses_ik = MagicMock(return_value=True)
        node._drive_pulse = fake_pulse
        node._send_nav_goal = MagicMock(return_value=(True, ''))
        node._sim_sleep = lambda _s: None
        node._move_arm_to_pose = fake_move_pose
        node._open_gripper = MagicMock(return_value=True)
        node._move_arm_state = MagicMock(return_value=True)
        feedbacks = []
        node._publish_feedback = lambda *a, **kw: feedbacks.append((a, kw))

        node._execute_place(
            'p_husky_band', 'T4', 'husky_ur5e_1',
            {'object': 'test_block_4', 'location': 'conveyor_belt'},
        )

        assert len(pulses) >= 1
        assert pulses[0][0] > 0.0
        assert feedbacks[-1][1]['status'] == 'success'
        _, wy = recorded_drop['xy']
        assert 10.93 - 1e-4 <= wy <= 11.07 + 1e-4
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_support_fixture_of_finds_the_belt_but_not_small_pedestals():
    """An object resting on a large fixture reports it; pedestal / mid-air objects do not."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        node._pose_registry['conveyor_belt'] = (-4.50, 11.00, 0.0, (0.0, 0.0, 0.0, 1.0))
        node._pose_registry['test_pedestal_3'] = (2.0, 2.0, 0.0, (0.0, 0.0, 0.0, 1.0))
        name, pose = node._support_fixture_of(-5.831, 11.048, 0.535)
        assert name == 'conveyor_belt' and pose[:2] == (-4.50, 11.00)
        assert node._support_fixture_of(2.0, 2.0, 0.73) is None       # pedestal: not large
        assert node._support_fixture_of(-5.831, 11.048, 1.50) is None  # far above the belt
        assert node._support_fixture_of(-5.831, 10.30, 0.535) is None  # beside the belt

        south = (-3.91, 9.88, 0.13, (0.0, 0.0, 0.0, 1.0))
        north = (-5.8, 11.9, 0.13, (0.0, 0.0, 0.0, 1.0))
        assert node._fixture_side_angles('conveyor_belt', pose, south)[0] == pytest.approx(
            -math.pi / 2.0)
        assert node._fixture_side_angles('conveyor_belt', pose, north)[0] == pytest.approx(
            math.pi / 2.0)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_pick_from_belt_approaches_square_to_the_belt_on_the_real_map():
    """
    Regression (Gazebo handoff T6): picking a block off the conveyor belt.

    The old call asked for 0.70 m from the block itself; every such spot lies on
    the belt, so an unchecked goal on the belt edge was sent and Nav2 never got
    there. The pick must use the belt's standoff and a free, square-on goal.
    """
    rclpy.init()
    node = _init_node_with_poses()
    try:
        assert node._occ_map is not None
        node._pose_registry['conveyor_belt'] = (-4.50, 11.00, 0.0, (0.0, 0.0, 0.0, 1.0))
        node._pose_registry['test_block_6'] = (-5.831, 11.048, 0.535, (0.0, 0.0, 0.0, 1.0))
        node._pose_registry['a200_0002'] = (-3.91, 9.88, 0.13, yaw_quat_tuple(2.02))
        node._pose_registry['a200_0000'] = (-5.825, 11.832, 0.13, yaw_quat_tuple(-1.818))
        node._scene_managers['husky_ur5e_flat_1'] = node._scene_managers['b1z1_1']

        captured = {}

        def fake_align(robot, tx, ty, task_id, max_dist, pref, **kw):
            captured.update(kw, tx=tx, ty=ty, pref=pref)
            gx, gy, _ = node._compute_nav_goal(
                robot, tx, ty, 0.0, kw['nav_standoff'],
                max_standoff_dist=max(max_dist, kw['nav_standoff']),
                preferred_approach_angles=kw['preferred_approach_angles'],
                location_name=kw.get('location_name'), fixture_pose=kw.get('fixture_pose'))
            captured['goal'] = (gx, gy)
            return False, 'stop after alignment (test)'

        node._ensure_aligned = fake_align
        feedbacks = []
        node._publish_feedback = lambda *a, **kw: feedbacks.append(kw)
        node._execute_pick('p_belt', 'T6', 'husky_ur5e_flat_1', {'object': 'test_block_6'})

        prof = node._profiles['husky_ur5e_flat_1']
        assert captured.get('location_name') is None   # anchored on the block, not the belt
        assert captured['nav_standoff'] == prof.standoff_distance
        assert captured['preferred_approach_angles'][0] == pytest.approx(-math.pi / 2.0)
        gx, gy = captured['goal']
        assert gx == pytest.approx(-5.831, abs=0.05)
        assert gy == pytest.approx(11.048 - prof.standoff_distance, abs=0.05)
        assert node._occ_map.is_world_free(gx, gy, prof.robot_clearance_radius)
        assert feedbacks[-1]['status'] == 'failed'          # from the stubbed alignment
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_back_out_undoes_forward_align_pulses():
    """After pulsing up to a fixture, the robot reverses so Nav2 can plan out again."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        node._pose_registry['b1z1'] = (0.30, 0.0, 0.56, (0.0, 0.0, 0.0, 1.0))
        node._sim_sleep = lambda _s: None
        node._drive_pulse = MagicMock()
        node._pulse_hits_robot = MagicMock(return_value=False)

        node._back_out_after_pulses('b1z1_1', 'T')                 # no pulses recorded
        node._drive_pulse.assert_not_called()

        node._pulse_origin['b1z1_1'] = (0.0, 0.0)
        node._back_out_after_pulses('b1z1_1', 'T')
        args = node._drive_pulse.call_args[0]
        assert args[1] == pytest.approx(-node._BACK_OUT_SPEED_M_S)
        assert args[1] * -args[3] == pytest.approx(0.30)          # distance = speed * duration
        assert 'b1z1_1' not in node._pulse_origin

        node._drive_pulse.reset_mock()
        node._pulse_origin['b1z1_1'] = (0.0, 0.0)
        node._pulse_hits_robot.return_value = True                 # a robot right behind
        node._back_out_after_pulses('b1z1_1', 'T')
        node._drive_pulse.assert_not_called()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_robot_moves_clear_of_the_belt_after_its_last_subtask():
    """After its last subtask at the belt a robot leaves room on both sides; otherwise it stays."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        node._pose_registry['conveyor_belt'] = (-4.50, 11.00, 0.0, (0.0, 0.0, 0.0, 1.0))
        node._pose_registry['conveyor_belt::belt_surface'] = (0.0, 0.0, 0.5, (0.0, 0.0, 0.0, 1.0))
        poses = {
            'husky_ur5e_1': (-5.84, 12.05, 0.13, yaw_quat_tuple(-math.pi / 2.0)),  # faces belt
            'husky_ur5e_flat_1': (0.0, -3.0, 0.13, (0.0, 0.0, 0.0, 1.0)),
        }
        node._get_robot_pose = lambda r: poses.get(r)
        node._home_poses['husky_ur5e_1'] = (0.0, 3.0, 0.0)
        goals = []

        def fake_nav(robot, x, y, yaw, label, **kw):
            goals.append((robot, x, y, yaw, label))
            poses[robot] = (x, y, 0.13, (0.0, 0.0, 0.0, 1.0))
            return True, ''
        node._send_nav_goal = fake_nav

        clear = node._clear_distance('husky_ur5e_1')
        p1, p2 = node._profiles['husky_ur5e_1'], node._profiles['husky_ur5e_flat_1']
        assert clear == pytest.approx(
            p2.standoff_distance + p2.robot_clearance_radius
            + p1.robot_clearance_radius + node._ROBOT_SEPARATION_MARGIN_M
        )
        node._clear_fixture_area('husky_ur5e_1', 'T4')
        assert len(goals) == 1 and goals[0][4] == 'husky_ur5e_1_clear'
        _, x, y, yaw, _ = goals[0]
        assert y - 11.0 >= clear - 1e-6                     # stayed on its (north) side
        assert node._occ_map.is_world_free(x, y, clearance_radius=0.72)
        assert yaw == pytest.approx(-math.pi / 2.0)         # keeps its heading: backs out
        assert 'husky_ur5e_1' not in node._clearing_robots

        # Already far enough away (or nowhere near a belt): no move.
        node._clear_fixture_area('husky_ur5e_1', 'T4')
        poses['husky_ur5e_1'] = (2.0, 2.0, 0.13, (0.0, 0.0, 0.0, 1.0))
        node._clear_fixture_area('husky_ur5e_1', 'T4')
        assert len(goals) == 1

        # The worker only does this after the robot's last subtask.
        poses['husky_ur5e_1'] = (-3.9, 9.85, 0.13, (0.0, 0.0, 0.0, 1.0))  # south, by the box
        node._handle_subtask = lambda st: None
        for last in (False, True):
            node._robot_queues['husky_ur5e_1'].put(
                {'plan_id': 'p', 'task_id': 'T8', 'robot': 'husky_ur5e_1',
                 'required_skills': ['place'], 'args': {}, 'last_for_robot': last})
            node._robot_queues['husky_ur5e_1'].join()
            assert len(goals) == (1 if not last else 2)
        _, x, y, _, _ = goals[1]
        assert 11.0 - y >= clear - 1e-6                     # moved further south
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_robot_still_moving_clear_is_waited_for_not_parked():
    """A robot moving off the belt is waited for; no park request is queued for it."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        poses = {
            'husky_ur5e_flat_1': (-3.90, 8.0, 0.13, (0.0, 0.0, 0.0, 1.0)),
            'husky_ur5e_1': (-3.93, 9.85, 0.13, (0.0, 0.0, 0.0, 1.0)),
        }
        node._get_robot_pose = lambda r: poses.get(r)
        node._home_poses['husky_ur5e_1'] = (2.0, 1.0, 0.0)
        import queue
        q = queue.Queue()
        node._robot_queues['husky_ur5e_1'] = q
        node._busy_robots.add('husky_ur5e_1')
        node._clearing_robots.add('husky_ur5e_1')
        waits = []

        def moving_away(_s):
            waits.append(1)
            poses['husky_ur5e_1'] = (-3.93, 7.0 - len(waits), 0.13, (0.0, 0.0, 0.0, 1.0))
        node._sim_sleep = moving_away
        node._clear_idle_robots_near('husky_ur5e_flat_1', -3.93, 10.95, 'T6', standoff=1.2,
                                     max_standoff=1.2,
                                     approach_angles=[-math.pi / 2.0, math.pi / 2.0])
        assert q.empty() and len(waits) >= 1
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_idle_robot_blocking_a_pick_is_parked_but_busy_or_cargo_robots_are_not():
    """An idle robot standing at the pick spot is sent home; a busy one is left alone."""
    rclpy.init()
    node = _init_node_with_poses()
    try:
        poses = {
            'husky_ur5e_flat_1': (-3.90, 12.2, 0.13, (0.0, 0.0, 0.0, 1.0)),
            'husky_ur5e_1': (-3.93, 9.85, 0.13, (0.0, 0.0, 0.0, 1.0)),   # parked at the spot
        }
        node._get_robot_pose = lambda r: poses.get(r)
        node._home_poses['husky_ur5e_1'] = (2.0, 1.0, 0.0)
        node._sim_sleep = lambda _s: None
        import queue
        q = queue.Queue()                    # not the one the worker thread drains
        node._robot_queues['husky_ur5e_1'] = q

        node._busy_robots.add('husky_ur5e_1')                      # busy: not touched
        node._clear_idle_robots_near('husky_ur5e_flat_1', -3.92, 10.95, 'T6')
        assert q.empty()

        node._busy_robots.discard('husky_ur5e_1')

        def drive_home(_s):                                         # simulate parking
            poses['husky_ur5e_1'] = (2.0, 1.0, 0.13, (0.0, 0.0, 0.0, 1.0))
        node._sim_sleep = drive_home
        node._clear_idle_robots_near('husky_ur5e_flat_1', -3.92, 10.95, 'T6')
        assert q.get_nowait() == {'internal': 'park', 'robot': 'husky_ur5e_1'}

        # With the approach's spot search (real map): only park when it really blocks.
        assert node._occ_map is not None
        sides = [-math.pi / 2.0, math.pi / 2.0]
        node._sim_sleep = lambda _s: None
        # Run 6: robot_base blocks the north side, husky_ur5e_1 the south -> park.
        poses['husky_ur5e_1'] = (-3.91, 9.96, 0.13, (0.0, 0.0, 0.0, 1.0))
        node._sim_sleep = drive_home
        node._clear_idle_robots_near('husky_ur5e_flat_1', -3.93, 10.95, 'T6', standoff=1.2,
                                     max_standoff=1.2, approach_angles=sides)
        assert q.get_nowait()['internal'] == 'park'
        # Runs 7-9: husky_ur5e_1 placed from the north; the south side is free -> stay.
        poses['husky_ur5e_1'] = (-5.84, 12.05, 0.13, (0.0, 0.0, 0.0, 1.0))
        poses['husky_ur5e_flat_1'] = (-3.90, 9.0, 0.13, (0.0, 0.0, 0.0, 1.0))
        node._clear_idle_robots_near('husky_ur5e_flat_1', -5.92, 11.05, 'T6', standoff=1.2,
                                     max_standoff=1.2, approach_angles=sides)
        assert q.empty()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def _yaw_quat(yaw):
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


@pytest.mark.parametrize('robot_xy, yaw, target', [
    ((-16.81, 15.37), 1.11, (-16.5, 16.0)),     # pedestal 9 pick pose, run of 2026-12-17
    ((-26.63, 0.41), -2.61, (-27.23, 0.06)),    # pedestal 3 (open floor)
])
def test_back_off_for_turn_reverses_until_turn_is_safe(robot_xy, yaw, target):
    """After a pedestal pick/place the Husky reverses until its corners clear the pedestal."""
    rclpy.init()
    node = MobileRobotController()
    try:
        robot = 'husky_ur5e_1'
        prof = node._profiles[robot]
        assert node._occ_map is not None
        node._get_robot_pose = MagicMock(
            return_value=(robot_xy[0], robot_xy[1], 5.2, _yaw_quat(yaw)))
        node._pulse_hits_robot = MagicMock(return_value=False)
        node._drive_pulse = MagicMock()
        node._back_off_for_turn(robot, 'T6', *target)
        node._drive_pulse.assert_called_once()
        _, vx, wz, dur = node._drive_pulse.call_args.args[:4]
        assert vx < 0.0 and wz == 0.0
        dist = -vx * dur
        assert 0.0 < dist <= node._TURN_ROOM_MAX_REVERSE_M + 1e-9
        ex = robot_xy[0] - dist * math.cos(yaw)
        ey = robot_xy[1] - dist * math.sin(yaw)
        assert math.hypot(ex - target[0], ey - target[1]) >= (
            prof.robot_clearance_radius + node._TURN_ROOM_TARGET_MARGIN_M - 1e-6)
        assert node._occ_map.is_world_free(
            ex, ey, prof.robot_clearance_radius + node._TURN_ROOM_MAP_MARGIN_M)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_back_off_for_turn_skips_large_fixtures_and_safe_poses():
    """No motion at the conveyor belt (no own map cells) or when a turn is already safe."""
    rclpy.init()
    node = MobileRobotController()
    try:
        robot = 'husky_ur5e_1'
        node._pulse_hits_robot = MagicMock(return_value=False)
        node._drive_pulse = MagicMock()
        node._get_robot_pose = MagicMock(return_value=(-4.9, 9.87, 0.0, _yaw_quat(1.23)))
        node._back_off_for_turn(robot, 'T4', -4.5, 11.0)              # belt
        node._get_robot_pose = MagicMock(return_value=(-25.8, 0.06, 0.0, _yaw_quat(3.14)))
        node._back_off_for_turn(robot, 'T2', -27.23, 0.06)            # 1.43 m away already
        node._drive_pulse.assert_not_called()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
