"""Distances and gradients between the robot's and the obstacles' superquadrics.

Subscribes joint_states and obstacle_shape_states, publishes on sdf (Float64MultiArray)
    [stamp, d (N pairs), gradients (N, 2, 6)]
in the order of distance.collision_pairs; gradients[k, 0] is dd/d(p, phi) of the pair's second shape, [k, 1] of its
first. The pairs are split over ``distance.workers`` processes that run at ``rate_hz`` on the latest poses.

python -m sq_cbf.nodes.distance_server --scene cluttered_table [--config my.yaml]
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time

import numpy as np
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64MultiArray

from sq_cbf.config import Setup
from sq_cbf.distance import DistanceModel, collision_pairs
from sq_cbf.fr3 import FR3Kinematics, superquadric_poses
from sq_cbf.geometry import quat_xyzw_to_R
from sq_cbf.nodes import run

PENETRATION_M = 1e-3       # penetration flag: some distance below -1 mm


def _write_pose(poses: np.ndarray, i: int, T: np.ndarray) -> None:
    poses[i, :9], poses[i, 9:] = T[:3, :3].ravel(), T[:3, 3]


def _worker(pairs, pair_idx, shapes, resolution, rate_hz, poses_shm, dists_shm, grads_shm, stop, parent_pid):
    """Distances of ``pairs`` (indices ``pair_idx`` in the full list) at rate_hz, on the latest poses."""
    model = DistanceModel(shapes, resolution, ids={s for pair in pairs for s in pair})
    poses = np.frombuffer(poses_shm.get_obj()).reshape(-1, 12)
    dists = np.frombuffer(dists_shm.get_obj())
    grads = np.frombuffer(grads_shm.get_obj()).reshape(-1, 2, 6)
    period, t_next = 1.0 / rate_hz, time.monotonic()
    while not stop.is_set() and os.getppid() == parent_pid:
        with poses_shm.get_lock():
            P = poses.copy()
        if np.isfinite(P).all():
            T = np.tile(np.eye(4), (len(P), 1, 1))
            T[:, :3, :3], T[:, :3, 3] = P[:, :9].reshape(-1, 3, 3), P[:, 9:]
            out = [model(i, j, T[i], T[j]) for i, j in pairs]
            with dists_shm.get_lock():
                for k, (d, g_i, g_j) in zip(pair_idx, out):
                    dists[k], grads[k, 0], grads[k, 1] = d, g_j, g_i
        t_next = max(t_next + period, time.monotonic())        # a cycle that ran over is not caught up
        time.sleep(max(0.0, t_next - time.monotonic()))


class DistanceServer(Node):
    def __init__(self, setup: Setup, cfg: dict):
        super().__init__("distance_server")
        shapes, self.n_robot = setup.shapes, len(setup.robot)
        self.robot_shapes, self.n_obstacles = setup.robot, len(setup.obstacles)
        self.pairs = collision_pairs(setup.robot, len(setup.obstacles), cfg["self_collision"])
        self.kin = FR3Kinematics()

        ctx = mp.get_context("spawn")
        self.poses_shm = ctx.Array("d", len(shapes) * 12)
        self.dists_shm = ctx.Array("d", len(self.pairs))
        self.grads_shm = ctx.Array("d", len(self.pairs) * 12)
        self.poses = np.frombuffer(self.poses_shm.get_obj()).reshape(-1, 12)
        self.dists = np.frombuffer(self.dists_shm.get_obj())
        self.grads = np.frombuffer(self.grads_shm.get_obj())
        self.poses[:self.n_robot] = np.nan                       # until the first joint state
        self.dists[:] = np.nan
        self.set_obstacle_states(setup.initial_obstacle_states())

        self.stop = ctx.Event()
        n_workers = max(1, min(int(cfg["distance"]["workers"]), len(self.pairs)))
        self.workers = []
        for idx in np.array_split(np.arange(len(self.pairs)), n_workers):
            p = ctx.Process(target=_worker, name=f"distance_worker_{len(self.workers)}", daemon=True,
                            args=([self.pairs[k] for k in idx], idx.tolist(), shapes, cfg["distance"]["hull_resolution"],
                                  cfg["rate_hz"], self.poses_shm, self.dists_shm, self.grads_shm, self.stop, os.getpid()))
            p.start()
            self.workers.append(p)

        t = cfg["topics"]
        self.pub_sdf = self.create_publisher(Float64MultiArray, t["sdf"], 1)
        self.pub_penetration = self.create_publisher(Bool, t["penetration"], 1)
        self.create_subscription(JointState, t["joint_states"], self.on_joint_state, 1)
        self.create_subscription(Float64MultiArray, t["obstacle_states"], self.on_obstacles, 1)
        self.create_timer(1.0 / cfg["rate_hz"], self.publish)
        self.get_logger().info(f"{len(self.pairs)} superquadric pairs on {n_workers} workers")

    def set_obstacle_states(self, rows: np.ndarray) -> None:
        with self.poses_shm.get_lock():
            for k, row in enumerate(rows):
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = quat_xyzw_to_R(row[3:7]), row[:3]
                _write_pose(self.poses, self.n_robot + k, T)

    def on_joint_state(self, msg: JointState) -> None:
        T = superquadric_poses(self.kin, self.robot_shapes, np.asarray(msg.position[:self.kin.n], dtype=float))
        with self.poses_shm.get_lock():
            for i, T_i in enumerate(T):
                _write_pose(self.poses, i, T_i)

    def on_obstacles(self, msg: Float64MultiArray) -> None:
        if len(msg.data) != 13 * self.n_obstacles:
            self.get_logger().error(f"obstacle_states: {len(msg.data)} values, expected 13 x {self.n_obstacles} "
                                    "(is the obstacle publisher running with the same scene?)", throttle_duration_sec=2.0)
            return
        self.set_obstacle_states(np.asarray(msg.data, dtype=float).reshape(-1, 13))

    def publish(self) -> None:
        with self.dists_shm.get_lock():
            dists, grads = self.dists.copy(), self.grads.copy()
        if not np.isfinite(dists).all():
            self.get_logger().info("waiting for joint_states", throttle_duration_sec=5.0)
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        self.pub_sdf.publish(Float64MultiArray(data=np.concatenate([[now], dists, grads]).tolist()))
        self.pub_penetration.publish(Bool(data=bool(dists.min() < -PENETRATION_M)))

    def close(self) -> None:
        self.stop.set()
        for p in self.workers:
            p.join(timeout=1.0)
            if p.is_alive():
                p.terminate()


if __name__ == "__main__":
    run(DistanceServer, "sq_cbf.nodes.distance_server")
