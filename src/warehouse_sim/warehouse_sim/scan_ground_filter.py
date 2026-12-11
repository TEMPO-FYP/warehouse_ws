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
Drop 2D-lidar returns that land on a drivable surface (floor, ramp, mezzanine).

A planar lidar facing the ramp, or tilted while climbing it, hits the slope or the
floor ahead. Nav2 would mark those hits as a wall across the lane. This node
projects every return into the map frame in 3D (TF is 3D: odometry runs with
``dimensions: 3``) and replaces returns within ``tolerance`` of the known surface
height (``warehouse_sim.nav_layers``) with ``+inf``. Walls, railings and objects
stand above the surface and are kept.

Feed the output to costmap *marking*; keep the raw scan as a clearing-only source
so free space along the dropped rays is still cleared.
"""

from typing import Optional

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
import tf2_ros
from warehouse_sim.nav_layers import filter_ranges, NavLayers, quat_to_matrix


class ScanGroundFilter(Node):
    """Republish a LaserScan without returns that hit the drivable surface."""

    def __init__(self) -> None:
        """Declare parameters, load the layers file and wire the scan topics."""
        super().__init__('scan_ground_filter')
        self.declare_parameter('scan_in', 'sensors/lidar2d_0/scan')
        self.declare_parameter('scan_out', 'sensors/lidar2d_0/scan_filtered')
        self.declare_parameter('target_frame', 'map')
        self.declare_parameter('tolerance', 0.15)
        self.declare_parameter('layers_file', '')

        layers_file = str(self.get_parameter('layers_file').value)
        self._layers: Optional[NavLayers] = (
            NavLayers.from_file(layers_file) if layers_file else NavLayers.load_default()
        )
        if self._layers is None:
            self.get_logger().warn('No warehouse_map_layers.yaml found; passing scans through.')
        self._target = str(self.get_parameter('target_frame').value)
        self._tolerance = float(self.get_parameter('tolerance').value)

        self._tf_buffer = tf2_ros.Buffer()
        # The listener needs its own thread: a lookup that waits inside the scan callback
        # would otherwise block the executor that delivers the TF messages it waits for.
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self, spin_thread=True)
        self._pub = self.create_publisher(
            LaserScan, str(self.get_parameter('scan_out').value), qos_profile_sensor_data)
        self.create_subscription(
            LaserScan, str(self.get_parameter('scan_in').value), self._on_scan,
            qos_profile_sensor_data)
        self._passed_through = 0

    def _lookup(self, msg: LaserScan):
        """Transform at the scan stamp, else the latest one (error is a few mm at 1 m/s)."""
        frame = msg.header.frame_id
        try:
            return self._tf_buffer.lookup_transform(
                self._target, frame, Time.from_msg(msg.header.stamp),
                timeout=Duration(seconds=0.02))
        except tf2_ros.TransformException:
            return self._tf_buffer.lookup_transform(self._target, frame, Time())

    def _on_scan(self, msg: LaserScan) -> None:
        if self._layers is None:
            self._pub.publish(msg)
            return
        try:
            tf = self._lookup(msg)
        except tf2_ros.TransformException as exc:  # TF not ready yet: pass the scan through
            self._passed_through += 1
            if self._passed_through % 200 == 1:
                self.get_logger().warn(
                    f'TF {self._target}<-{msg.header.frame_id} unavailable ({exc}); '
                    f'passing scans through unfiltered ({self._passed_through} so far).')
            self._pub.publish(msg)
            return
        q = tf.transform.rotation
        t = tf.transform.translation
        ranges = filter_ranges(
            np.asarray(msg.ranges), msg.angle_min, msg.angle_increment,
            quat_to_matrix(q.x, q.y, q.z, q.w), np.array([t.x, t.y, t.z]),
            self._layers, self._tolerance)
        msg.ranges = ranges.tolist()
        self._pub.publish(msg)


def main(args=None) -> None:
    """Run the scan ground filter node."""
    rclpy.init(args=args)
    node = ScanGroundFilter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
