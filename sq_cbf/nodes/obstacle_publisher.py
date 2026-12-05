"""Publishes the obstacle superquadrics of a scene (obstacle_shape_states: 13 values per superquadric, p, q_xyzw, v, w).

World-fixed superquadrics stay where the scene file puts them. Superquadrics attached to an object follow its pose and
twist from object_states (13 values per scene object, in scene file order: p, q_xyzw, linear velocity of the object
origin, angular velocity), e.g. from an object pose tracker. A row of NaN keeps the object's last pose at rest. Until
the first message the objects stand at their start pose; when messages stop for longer than object_timeout_s, the
objects keep their pose and lose their velocity.

python -m sq_cbf.nodes.obstacle_publisher --scene moving_bar [--config my.yaml]
"""
from __future__ import annotations

import time

import numpy as np
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

from sq_cbf.config import Setup
from sq_cbf.geometry import quat_xyzw_to_R
from sq_cbf.nodes import run
from sq_cbf.scene import world_states


class ObstaclePublisher(Node):
    def __init__(self, setup: Setup, cfg: dict):
        super().__init__("obstacle_publisher")
        self.obstacles = setup.obstacles
        self.object_names = list(setup.object_poses)
        self.poses = dict(setup.object_poses)
        self.twists = {name: np.zeros(6) for name in self.object_names}
        self.object_timeout_s, self.last_object_msg = cfg["object_timeout_s"], None
        topics = cfg["topics"]
        self.pub = self.create_publisher(Float64MultiArray, topics["obstacle_states"], 1)
        if self.object_names:
            self.create_subscription(Float64MultiArray, topics["object_states"], self.on_objects, 1)
        self.create_timer(1.0 / cfg["rate_hz"], self.publish)

    def on_objects(self, msg: Float64MultiArray) -> None:
        if len(msg.data) != 13 * len(self.object_names):
            self.get_logger().error(f"object_states: {len(msg.data)} values, expected 13 x {len(self.object_names)} "
                                    f"({', '.join(self.object_names)})", throttle_duration_sec=2.0)
            return
        for name, row in zip(self.object_names, np.asarray(msg.data, dtype=float).reshape(-1, 13)):
            if not np.isfinite(row).all():           # no pose for this object: keep the last one, at rest
                self.twists[name] = np.zeros(6)
                continue
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = quat_xyzw_to_R(row[3:7]), row[:3]
            self.poses[name], self.twists[name] = T, row[7:13].copy()
        self.last_object_msg = time.monotonic()

    def publish(self) -> None:
        if self.last_object_msg is not None and time.monotonic() - self.last_object_msg > self.object_timeout_s:
            self.twists = {name: np.zeros(6) for name in self.object_names}
        msg = Float64MultiArray()
        msg.data = world_states(self.obstacles, self.poses, self.twists).ravel().tolist()
        self.pub.publish(msg)


if __name__ == "__main__":
    run(ObstaclePublisher, "sq_cbf.nodes.obstacle_publisher")
