"""Closed loop without a robot: a kinematic FR3 integrates the certified joint velocity; a joint-space P controller
towards --goal is the reference controller. Starts the obstacle publisher, the distance server and the safety filter as
on the real robot, and prints the smallest robot-obstacle distance and how far the arm got.

python examples/closed_loop.py --scene three_bars [--seconds 12] [--start q1 .. q7] [--goal q1 .. q7] [--no-filter]
                                [--object-speed vx vy vz]

--no-filter integrates the nominal velocity instead (the reference controller alone). --object-speed moves the scene's
first object at a constant velocity (for scenes with tracked objects, e.g. examples/scenes/moving_box.yaml).
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from sq_cbf.config import load_config, load_setup
from sq_cbf.distance import collision_pairs
from sq_cbf.geometry import R_to_quat_xyzw

JOINTS = [f"fr3_joint{i}" for i in range(1, 8)]
START = [0.0, -0.3, 0.0, -2.2, 0.0, 2.0, 0.785]      # hand raised above the table, clear of the scenes' objects
COMMAND_TIMEOUT_S = 0.25          # the robot stops when certified commands stop


class KinematicRobot(Node):
    def __init__(self, cfg, start, goal, use_filter, n_pairs, object_poses, object_speed, rate_hz=100.0):
        super().__init__("kinematic_robot")
        t = cfg["topics"]
        self.q, self.goal, self.hold, self.use_filter, self.dt = np.array(start, float), np.asarray(goal, float), True, use_filter, 1.0 / rate_hz
        self.u, self.t_u, self.n_certified = np.zeros(7), None, 0
        self.n_pairs, self.dists, self.min_dist = n_pairs, None, np.inf
        self.object_poses, self.object_speed, self.t0 = object_poses, np.asarray(object_speed, float), time.monotonic()
        self.pub_js = self.create_publisher(JointState, t["joint_states"], 3)
        self.pub_nominal = self.create_publisher(JointState, t["nominal"], 1)
        self.pub_objects = self.create_publisher(Float64MultiArray, t["object_states"], 1)
        self.create_subscription(JointState, t["certified"], self.on_certified, 1)
        self.create_subscription(Float64MultiArray, t["sdf"], self.on_sdf, 1)
        self.create_timer(self.dt, self.step)

    def on_certified(self, msg):
        self.u, self.t_u, self.n_certified = np.asarray(msg.velocity[:7], float), time.monotonic(), self.n_certified + 1

    def on_sdf(self, msg):
        self.dists = np.asarray(msg.data[1:1 + self.n_pairs], float)
        self.min_dist = min(self.min_dist, float(self.dists.min()))

    def joint_state(self, velocity):
        msg = JointState(name=JOINTS, position=self.q.tolist(), velocity=list(velocity), effort=[0.0] * 7)
        msg.header.stamp = self.get_clock().now().to_msg()
        return msg

    def step(self):
        u_nominal = np.zeros(7) if self.hold else np.clip(1.5 * (self.goal - self.q), -0.5, 0.5)
        if not self.use_filter:
            u = u_nominal
        elif self.t_u is not None and time.monotonic() - self.t_u < COMMAND_TIMEOUT_S:
            u = self.u
        else:
            u = np.zeros(7)
        self.q = self.q + u * self.dt
        self.pub_js.publish(self.joint_state(u))
        self.pub_nominal.publish(self.joint_state(u_nominal))
        if self.object_poses and np.any(self.object_speed):
            rows = []
            for k, T in enumerate(self.object_poses.values()):
                v = self.object_speed if k == 0 and not self.hold else np.zeros(3)
                p = T[:3, 3] + (self.object_speed * (time.monotonic() - self.t0) if k == 0 and not self.hold else 0.0)
                rows.append(np.concatenate([p, R_to_quat_xyzw(T[:3, :3]), v, np.zeros(3)]))
            self.pub_objects.publish(Float64MultiArray(data=np.concatenate(rows).tolist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--start", type=float, nargs=7, default=START)
    ap.add_argument("--goal", type=float, nargs=7, default=[0.55, 0.75, 0.0, -1.75, 0.0, 2.5, 0.7854])
    ap.add_argument("--no-filter", action="store_true")
    ap.add_argument("--object-speed", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    args = ap.parse_args()
    cfg = load_config(args.config)
    setup = load_setup(args.scene, cfg)
    n_pairs = len(collision_pairs(setup.robot, len(setup.obstacles), cfg["self_collision"]))

    node_args = ["--scene", args.scene] + (["--config", args.config] if args.config else [])
    nodes = ["obstacle_publisher", "distance_server"] + ([] if args.no_filter else ["safety_filter"])
    log_dir = tempfile.mkdtemp(prefix="sq_cbf_")
    logs = {n: os.path.join(log_dir, n + ".log") for n in nodes}
    procs = [subprocess.Popen([sys.executable, "-m", f"sq_cbf.nodes.{n}"] + node_args, stdout=open(logs[n], "w"),
                              stderr=subprocess.STDOUT, start_new_session=True) for n in nodes]
    rclpy.init()
    robot = KinematicRobot(cfg, args.start, args.goal, not args.no_filter, n_pairs, setup.object_poses, args.object_speed)
    try:
        t_start = time.monotonic()           # the arm and the objects stand still until distances (and commands) arrive
        while robot.dists is None or (not args.no_filter and robot.n_certified == 0):
            rclpy.spin_once(robot, timeout_sec=0.05)
            if time.monotonic() - t_start > 120 or any(p.poll() is not None for p in procs):
                for n in nodes:
                    print(f"--- {n}\n" + "".join(open(logs[n]).readlines()[-25:]))
                raise SystemExit("the nodes did not come up")
        print(f"start: smallest distance {robot.dists.min():.3f} m")
        robot.hold, robot.min_dist, robot.t0 = False, np.inf, time.monotonic()
        while time.monotonic() - robot.t0 < args.seconds:
            rclpy.spin_once(robot, timeout_sec=0.01)
        qp_failures = 0 if args.no_filter else sum("QP failed" in line for line in open(logs["safety_filter"]))
        print(json.dumps({"scene": args.scene, "filter": not args.no_filter, "pairs": n_pairs,
                          "min_distance_m": round(robot.min_dist, 4), "offset_sdf_m": cfg["filter"]["offset_sdf_m"],
                          "goal_error_rad": round(float(np.abs(robot.goal - robot.q).max()), 3), "qp_failure_logs": qp_failures,
                          "final_q": np.round(robot.q, 3).tolist()}))
    finally:
        for p in procs:
            for sig in (signal.SIGINT, signal.SIGKILL):
                try:
                    os.killpg(p.pid, sig)
                except ProcessLookupError:
                    pass
                time.sleep(0.5 if sig == signal.SIGINT else 0.0)
        robot.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
