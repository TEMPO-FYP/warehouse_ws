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

"""Nav2 navigation stack for Clearpath Husky A200 using shared /map and ground-truth odom."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, PushRosNamespace
from nav2_common.launch import RewrittenYaml


def _resolve_namespace(raw_ns: str) -> str:
    clean = raw_ns.strip().strip('/')
    return clean or 'a200_0001'


# Obstacle heights are compared in the costmap's global frame (odom / map), and
# odometry is 3D: on the mezzanine (floor z = 5.08 m) scan points sit at z ~ 5.5 m.
# Cover the ground floor, the ramp and the mezzanine.
MAX_OBSTACLE_HEIGHT = '7.0'


def _scan_layer_rewrites(prefix: str, filtered_topic: str, raw_topic: str) -> dict:
    """
    Mark obstacles from the ground-filtered scan; clear free space with the raw scan.

    scan_ground_filter drops returns that hit the floor/ramp/mezzanine surface (the
    slope ahead of the ramp foot would otherwise be marked as a wall). The raw scan
    is kept as a clearing-only source so free space along those rays is still cleared.
    """
    rewrites = {
        f'{prefix}.max_obstacle_height': MAX_OBSTACLE_HEIGHT,
        f'{prefix}.observation_sources': 'scan scan_clear',
        f'{prefix}.scan.topic': filtered_topic,
        f'{prefix}.scan.max_obstacle_height': MAX_OBSTACLE_HEIGHT,
    }
    clear = {
        'topic': raw_topic,
        'data_type': 'LaserScan',
        'marking': 'false',
        'clearing': 'true',
        'max_obstacle_height': MAX_OBSTACLE_HEIGHT,
        'raytrace_max_range': '3.0',
        'raytrace_min_range': '0.0',
        'obstacle_max_range': '2.5',
        'obstacle_min_range': '0.0',
    }
    rewrites.update({f'{prefix}.scan_clear.{k}': v for k, v in clear.items()})
    return rewrites


def _build_nav2(context, pkg_nav2_bringup: str, pkg_clearpath_nav2: str):
    ns = _resolve_namespace(LaunchConfiguration('namespace').perform(context))
    use_sim_time = LaunchConfiguration('use_sim_time').perform(context).strip()
    max_speed = LaunchConfiguration('max_speed').perform(context).strip()

    scan_topic = f'/{ns}/sensors/lidar2d_0/scan'
    filtered_scan_topic = f'/{ns}/sensors/lidar2d_0/scan_filtered'
    odom_topic = f'/{ns}/ground_truth/odom'

    local_voxel = 'local_costmap.local_costmap.ros__parameters.voxel_layer'
    global_obstacle = 'global_costmap.global_costmap.ros__parameters.obstacle_layer'
    nav2_params = RewrittenYaml(
        source_file=os.path.join(pkg_clearpath_nav2, 'config', 'a200', 'nav2.yaml'),
        param_rewrites={
            **_scan_layer_rewrites(local_voxel, filtered_scan_topic, scan_topic),
            **_scan_layer_rewrites(global_obstacle, filtered_scan_topic, scan_topic),
            # Default 16 x 0.05 m voxels only cover z < 0.8 m in the odom frame, which the
            # lidar leaves a few metres up the ramp. 16 x 0.5 m covers 0..8 m.
            f'{local_voxel}.z_resolution': '0.5',
            f'{local_voxel}.z_voxels': '16',
            # Collision monitor filters heights in base_link, so only the topic changes.
            'collision_monitor.ros__parameters.scan.topic': filtered_scan_topic,
            'controller_server.ros__parameters.FollowPath.motion_model': 'DiffDrive',
            'controller_server.ros__parameters.FollowPath.TwirlingCritic.enabled': 'false',
            'controller_server.ros__parameters.FollowPath.vx_max': max_speed,
            'global_costmap.global_costmap.ros__parameters.rolling_window': 'false',
            'local_costmap.local_costmap.ros__parameters.static_layer.map_topic': '/map',
            'global_costmap.global_costmap.ros__parameters.static_layer.map_topic': '/map',
            'bt_navigator.ros__parameters.odom_topic': odom_topic,
            'controller_server.ros__parameters.odom_topic': odom_topic,
            'velocity_smoother.ros__parameters.odom_topic': odom_topic,
            'bt_navigator.ros__parameters.default_server_timeout': '1000',
            'controller_server.ros__parameters.progress_checker.movement_time_allowance': '30.0',
            'controller_server.ros__parameters.costmap_update_timeout': '2.0',
        },
        convert_types=True,
    )

    navigation = GroupAction([
        PushRosNamespace(ns),
        Node(
            package='warehouse_sim',
            executable='scan_ground_filter',
            name='scan_ground_filter',
            output='screen',
            parameters=[{
                'use_sim_time': use_sim_time.lower() == 'true',
                'scan_in': scan_topic,
                'scan_out': filtered_scan_topic,
                'target_frame': 'map',
            }],
            remappings=[('/tf', 'tf'), ('/tf_static', 'tf_static')],
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(pkg_nav2_bringup, 'launch', 'navigation_launch.py')
            ),
            launch_arguments=[
                ('namespace', ns),
                ('use_sim_time', use_sim_time),
                ('params_file', nav2_params),
                ('autostart', 'true'),
                ('use_composition', 'False'),
                ('use_respawn', 'false'),
            ],
        ),
    ])

    return [navigation]


def generate_launch_description():
    """Bring up namespaced Nav2 for Husky A200 against shared /map."""
    pkg_nav2_bringup = get_package_share_directory('nav2_bringup')
    pkg_clearpath_nav2 = get_package_share_directory('clearpath_nav2_demos')

    return LaunchDescription([
        DeclareLaunchArgument(
            'namespace',
            default_value='a200_0001',
            description='ROS namespace for this Husky Nav2 stack',
        ),
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='true',
            choices=['true', 'false'],
            description='Use simulation clock',
        ),
        DeclareLaunchArgument(
            'max_speed',
            default_value='1.0',
            description='Max forward speed in m/s',
        ),
        OpaqueFunction(function=_build_nav2, args=[pkg_nav2_bringup, pkg_clearpath_nav2]),
    ])
