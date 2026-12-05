"""RViz markers (MarkerArray on the markers topic) of the robot's and the obstacles' superquadrics.

Robot superquadrics are drawn in their link frames (fr3_link<k>, from the robot's TF), obstacles in the base frame from
obstacle_shape_states. The robot turns red while the distance server reports a penetration.

python -m sq_cbf.nodes.visualizer --scene cluttered_table [--config my.yaml]
"""
from __future__ import annotations

import numpy as np
from geometry_msgs.msg import Point, Pose
from rclpy.node import Node
from std_msgs.msg import Bool, ColorRGBA, Float64MultiArray
from visualization_msgs.msg import Marker, MarkerArray

from sq_cbf.config import Setup
from sq_cbf.geometry import R_to_quat_xyzw
from sq_cbf.nodes import run
from sq_cbf.superquadric import mesh

BASE_FRAME = "fr3_link0"
ROBOT, OBSTACLE, PENETRATION = ColorRGBA(r=0.0, g=0.3, b=1.0, a=0.3), ColorRGBA(r=1.0, a=0.75), ColorRGBA(r=1.0, a=0.6)
RATE_HZ = 30.0


def _pose(position, quat_xyzw) -> Pose:
    p = Pose()
    p.position.x, p.position.y, p.position.z = map(float, position)
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = map(float, quat_xyzw)
    return p


def _marker(k: int, shape, frame: str, color: ColorRGBA, res: int = 20) -> Marker:
    v, f = mesh(shape.scale, shape.exponent, res)
    m = Marker(id=k, ns="superquadrics", type=Marker.TRIANGLE_LIST, action=Marker.ADD, color=color)
    m.header.frame_id = frame
    m.scale.x = m.scale.y = m.scale.z = 1.0
    m.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in v[f.ravel()]]
    return m


class Visualizer(Node):
    def __init__(self, setup: Setup, cfg: dict):
        super().__init__("sq_visualizer")
        self.robot = [_marker(k, s, f"fr3_link{s.link}", ROBOT) for k, s in enumerate(setup.robot)]
        for m, s in zip(self.robot, setup.robot):
            m.pose = _pose(s.position, R_to_quat_xyzw(s.T_parent[:3, :3]))
        self.obstacles = [_marker(len(setup.robot) + k, s, BASE_FRAME, OBSTACLE) for k, s in enumerate(setup.obstacles)]
        self.on_obstacles(Float64MultiArray(data=setup.initial_obstacle_states().ravel().tolist()))
        t = cfg["topics"]
        self.pub = self.create_publisher(MarkerArray, t["markers"], 1)
        self.create_subscription(Float64MultiArray, t["obstacle_states"], self.on_obstacles, 1)
        self.create_subscription(Bool, t["penetration"], self.on_penetration, 1)
        self.create_timer(1.0 / RATE_HZ, self.publish)

    def on_obstacles(self, msg: Float64MultiArray) -> None:
        if len(msg.data) == 13 * len(self.obstacles):
            for m, row in zip(self.obstacles, np.asarray(msg.data).reshape(-1, 13)):
                m.pose = _pose(row[:3], row[3:7])

    def on_penetration(self, msg: Bool) -> None:
        for m in self.robot:
            m.color = PENETRATION if msg.data else ROBOT

    def publish(self) -> None:
        stamp = self.get_clock().now().to_msg()
        for m in self.robot + self.obstacles:
            m.header.stamp = stamp
        self.pub.publish(MarkerArray(markers=self.robot + self.obstacles))


if __name__ == "__main__":
    run(Visualizer, "sq_cbf.nodes.visualizer")
