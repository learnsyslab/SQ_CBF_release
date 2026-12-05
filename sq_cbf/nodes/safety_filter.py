"""SQ-CBF safety filter: certifies the joint velocity of a reference controller.

Subscribes nominal (JointState, velocity[0:7]), joint_states, sdf (distance_server) and obstacle_shape_states;
publishes certified: the nominal message with the certified velocity, at rate_hz. One CBF per superquadric pair,
h = d - offset_sdf_m, and optionally one on the manipulability mu = sqrt(det(J J^T)), h = mu - offset:

    dh/dq u >= -kappa(h) - dh/dt|_obstacles,      dh/dt|_obstacles = dd/d(p, phi)_obstacle [p_dot, phi_dot]_obstacle

The filter commands zero velocity while an input is missing or older than input_timeout_s, and when the QP fails.

python -m sq_cbf.nodes.safety_filter --scene cluttered_table [--config my.yaml]
"""
from __future__ import annotations

import copy
import time

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from sq_cbf.cbf import CbfQp, ClassK
from sq_cbf.config import Setup
from sq_cbf.distance import collision_pairs
from sq_cbf.fr3 import FR3Kinematics, velocity_bounds
from sq_cbf.geometry import quat_xyzw_to_R, twist_to_pose_rate
from sq_cbf.nodes import run


class SafetyFilter(Node):
    def __init__(self, setup: Setup, cfg: dict):
        super().__init__("safety_filter")
        f = cfg["filter"]
        self.kin, self.n = FR3Kinematics(), FR3Kinematics.n
        self.robot_shapes, self.n_robot = setup.robot, len(setup.robot)
        self.pairs = collision_pairs(setup.robot, len(setup.obstacles), cfg["self_collision"])
        self.dt, self.input_timeout_s = 1.0 / cfg["rate_hz"], f["input_timeout_s"]
        self.offset_sdf, self.kappa = f["offset_sdf_m"], ClassK(**f["class_k"])
        self.task_space_weight = f["task_space_weight"]
        m = f["manipulability"]
        self.manipulability = m["enabled"]
        self.offset_manip, self.kappa_manip = m["offset"], ClassK("linear", m["class_k_scale"], "linear", m["class_k_scale"])
        n_pairs = len(self.pairs)
        soft = f["slack_weight"] is not None
        self.qp = CbfQp(self.n, n_pairs + int(self.manipulability), n_slack=n_pairs if soft else 0,
                        slack_weight=f["slack_weight"] if soft else 0.0, solver=f["solver"])

        self.q = self.t_q = None
        self.nominal = self.t_nominal = None
        self.dists = self.grads = self.t_sdf = None
        self.obstacle_rates = np.zeros((len(setup.obstacles), 6))    # [p_dot, phi_dot] of each obstacle superquadric
        self.set_obstacle_states(setup.initial_obstacle_states())

        t = cfg["topics"]
        self.pub = self.create_publisher(JointState, t["certified"], 1)
        self.create_subscription(JointState, t["nominal"], self.on_nominal, 1)
        self.create_subscription(JointState, t["joint_states"], self.on_joint_state, 1)
        self.create_subscription(Float64MultiArray, t["sdf"], self.on_sdf, 1)
        self.create_subscription(Float64MultiArray, t["obstacle_states"], self.on_obstacles, 1)
        self.create_timer(self.dt, self.step)
        self.get_logger().info(f"{n_pairs} superquadric CBFs" + (" + manipulability CBF" if self.manipulability else ""))

    # ---------------------------------------------------------------- inputs

    def on_nominal(self, msg: JointState) -> None:
        if len(msg.velocity) < self.n:
            self.get_logger().error(f"nominal: {len(msg.velocity)} velocities, expected {self.n}", throttle_duration_sec=2.0)
            return
        self.nominal, self.t_nominal = msg, time.monotonic()

    def on_joint_state(self, msg: JointState) -> None:
        self.q, self.t_q = np.asarray(msg.position[:self.n], dtype=float), time.monotonic()

    def on_sdf(self, msg: Float64MultiArray) -> None:
        n = len(self.pairs)
        if len(msg.data) != 1 + 13 * n:
            self.get_logger().error(f"sdf: {len(msg.data)} values, expected {1 + 13 * n} for {n} pairs "
                                    "(is the distance server running with the same scene and config?)", throttle_duration_sec=2.0)
            return
        data = np.asarray(msg.data, dtype=float)
        self.dists, self.grads, self.t_sdf = data[1:1 + n], data[1 + n:].reshape(n, 2, 6), time.monotonic()

    def set_obstacle_states(self, rows: np.ndarray) -> None:
        for k, row in enumerate(rows):
            self.obstacle_rates[k] = twist_to_pose_rate(np.zeros(3), quat_xyzw_to_R(row[3:7])) @ row[7:13]

    def on_obstacles(self, msg: Float64MultiArray) -> None:
        if len(msg.data) != 13 * len(self.obstacle_rates):
            self.get_logger().error(f"obstacle_states: {len(msg.data)} values, expected 13 x {len(self.obstacle_rates)} "
                                    "(is the obstacle publisher running with the same scene?)", throttle_duration_sec=2.0)
            return
        self.set_obstacle_states(np.asarray(msg.data, dtype=float).reshape(-1, 13))

    # ---------------------------------------------------------------- filter

    def shape_jacobians(self, q: np.ndarray, J: np.ndarray) -> np.ndarray:
        """[N_robot, 6, 7] d(p, phi)/dq of every robot superquadric."""
        links = self.kin.link_poses(q)
        out = np.zeros((self.n_robot, 6, self.n))
        for s, shape in enumerate(self.robot_shapes):
            if shape.link > 0:
                T = links[shape.link - 1] @ shape.T_parent
                out[s, :, :shape.link] = twist_to_pose_rate(T[:3, 3], T[:3, :3]) @ J[:, :shape.link]
        return out

    def certify(self, q: np.ndarray, u_ref: np.ndarray) -> np.ndarray:
        J = self.kin.jacobian(q)
        J_shapes = self.shape_jacobians(q, J)
        A, b = np.zeros((self.qp.n_rows, self.n)), np.zeros(self.qp.n_rows)
        for k, (i, j) in enumerate(self.pairs):
            b[k] = -self.kappa(self.dists[k] - self.offset_sdf)
            for shape, grad in ((j, self.grads[k, 0]), (i, self.grads[k, 1])):
                if shape < self.n_robot:
                    A[k] += grad @ J_shapes[shape]
                else:
                    b[k] -= grad @ self.obstacle_rates[shape - self.n_robot]
        if self.manipulability:
            JJt = J @ J.T + 1e-8 * np.eye(6)
            mu = np.sqrt(np.linalg.det(JJt))
            M = J.T @ np.linalg.inv(JJt)
            A[-1] = [mu * np.trace(dJ @ M) for dJ in self.kin.jacobian_derivatives(J)]
            b[-1] = -self.kappa_manip(mu - self.offset_manip)
        W = J.T @ J if self.task_space_weight else np.eye(self.n)
        lb, ub = velocity_bounds(q, self.dt)
        return self.qp.solve(u_ref, W, A, b, lb, ub)

    def step(self) -> None:
        now = time.monotonic()
        stale = [name for name, t in (("joint_states", self.t_q), ("nominal", self.t_nominal), ("sdf", self.t_sdf))
                 if t is None or now - t > self.input_timeout_s]
        u = np.zeros(self.n)
        if stale:
            self.get_logger().warn(f"no recent {', '.join(stale)}: commanding zero velocity", throttle_duration_sec=5.0)
        else:
            try:
                u = self.certify(self.q, np.asarray(self.nominal.velocity[:self.n], dtype=float))
            except RuntimeError as e:
                self.get_logger().error(f"QP failed, commanding zero velocity: {e}", throttle_duration_sec=1.0)
        self.publish(u)

    def publish(self, u: np.ndarray) -> None:
        msg = copy.deepcopy(self.nominal) if self.nominal is not None else JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        velocity = list(msg.velocity)
        velocity[:self.n] = u.tolist()
        msg.velocity = velocity
        self.pub.publish(msg)

    def close(self) -> None:
        if rclpy.ok():
            self.publish(np.zeros(self.n))           # leave the robot with a zero command


if __name__ == "__main__":
    run(SafetyFilter, "sq_cbf.nodes.safety_filter")
