"""Franka Research 3: kinematics (product of exponentials on the DH frames), joint limits, superquadric body model.

Link frame k (1..7) is the DH frame joint k turns about (its z axis); link 0 is the robot base (fr3_link0).
"""
from __future__ import annotations

import numpy as np
import pinocchio as pin

from sq_cbf.geometry import R_to_rotvec, rotvec_to_R
from sq_cbf.superquadric import Superquadric

N_JOINTS = 7

# Modified DH parameters (alpha, a, d) of joints 1..7: T_k = Rx(alpha) Tx(a) Tz(d) Rz(q_k)
DH = [(0.0, 0.0, 0.333), (-np.pi / 2, 0.0, 0.0), (np.pi / 2, 0.0, 0.316), (np.pi / 2, 0.0825, 0.0),
      (-np.pi / 2, -0.0825, 0.384), (np.pi / 2, 0.0, 0.0), (np.pi / 2, 0.088, 0.0)]

# Limits (https://frankaemika.github.io/docs/control_parameters.html#limits-for-franka-research-3)
Q_MIN = np.array([-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159])
Q_MAX = np.array([2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159])
DQ_MAX = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26])
# position-dependent velocity limit: dq_max(q) = -c1 + sqrt(c2 (q_lim - q)) towards an end stop
_C1 = np.array([0.3, 0.2, 0.2, 0.3, 0.35, 0.35, 0.35])
_C2 = np.array([12.0, 5.17, 7.00, 8.00, 34.0, 11.0, 34.0])
_Q_UP = np.array([2.75010, 1.79180, 2.90650, -0.1458, 2.81010, 4.52050, 3.01960])
_Q_LOW = -np.array([2.75010, 1.79180, 2.90650, 3.0481, 2.81010, -0.54092, 3.01960])


def velocity_bounds(q, dt: float, margin: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Joint velocity box at q: the velocity limit, the position-dependent velocity limit and no step past the
    position limit within dt, each scaled by ``margin``."""
    q = np.asarray(q, dtype=float)
    lb = np.maximum.reduce([-margin * DQ_MAX,
                            margin * np.minimum(0.0, _C1 - np.sqrt(np.maximum(0.0, _C2 * (q - _Q_LOW)))),
                            (margin * Q_MIN - q) / dt])
    ub = np.minimum.reduce([margin * DQ_MAX,
                            margin * np.maximum(0.0, -_C1 + np.sqrt(np.maximum(0.0, _C2 * (_Q_UP - q)))),
                            (margin * Q_MAX - q) / dt])
    return lb, ub


class FR3Kinematics:
    """Space-frame product of exponentials: T_k(q) = exp(S_1 q_1) ... exp(S_k q_k) M_k."""

    n = N_JOINTS

    def __init__(self):
        M, self.home, self.screws = np.eye(4), [], []
        for alpha, a, d in DH:
            Tx = np.eye(4)
            Tx[:3, :3] = rotvec_to_R([alpha, 0.0, 0.0])
            Tx[:3, 3] = Tx[:3, :3] @ [a, 0.0, d]          # Rx(alpha) Tx(a) Tz(d)
            M = M @ Tx
            w = M[:3, 2]
            self.home.append(M.copy())
            self.screws.append(np.concatenate([-np.cross(w, M[:3, 3]), w]))

    def _exp(self, k: int, theta: float) -> np.ndarray:
        S = self.screws[k]
        return pin.exp6(pin.Motion(S[:3] * theta, S[3:] * theta)).homogeneous

    def link_poses(self, q) -> np.ndarray:
        """[7, 4, 4] world poses of link frames 1..7."""
        out, T = np.zeros((self.n, 4, 4)), np.eye(4)
        for k in range(self.n):
            T = T @ self._exp(k, q[k])
            out[k] = T @ self.home[k]
        return out

    def jacobian(self, q) -> np.ndarray:
        """6x7 space Jacobian; column k is the twist [v, w] of joint k (v: velocity of the point at the world origin)."""
        J, T = np.zeros((6, self.n)), np.eye(4)
        for k in range(self.n):
            J[:, k] = pin.SE3(T).toActionMatrix() @ self.screws[k]
            T = T @ self._exp(k, q[k])
        return J

    @staticmethod
    def jacobian_derivatives(J) -> np.ndarray:
        """[7, 6, 7] dJ/dq_i of the space Jacobian J: column j > i is ad(J_i) J_j, the others are zero."""
        n = J.shape[1]
        dJ = np.zeros((n, 6, n))
        for i in range(n):
            v, w = J[:3, i], J[3:, i]
            ad = np.block([[pin.skew(w), pin.skew(v)], [np.zeros((3, 3)), pin.skew(w)]])
            dJ[i, :, i + 1:] = ad @ J[:, i + 1:]
        return dJ


def _rv(*rotvecs) -> np.ndarray:
    """Rotation vector of the product of rotations given as rotation vectors."""
    R = np.eye(3)
    for rv in rotvecs:
        R = R @ rotvec_to_R(rv)
    return R_to_rotvec(R)


def robot_superquadrics(full_envelope: bool = True, with_camera: bool = False, with_finger: bool = False) -> list[Superquadric]:
    """The FR3 as superquadrics on its link frames (hand-made envelope of the arm, Franka hand attached)."""
    x90, deg = [np.pi / 2, 0.0, 0.0], np.pi / 180
    hand = _rv([0.0, 0.0, np.pi / 4], x90)                  # hand frame: flange turned by 45 deg about z
    hand_x90 = _rv(hand, x90)
    sq = [
        Superquadric("base_plate", [0.12, 0.1, 0.05], [0.3, 1.0], [-0.03, 0.0, 0.05], link=0),
        Superquadric("base", [0.07, 0.07, 0.125], [0.6, 1.0], [0.0, 0.0, 0.125], link=0),
        Superquadric("link1", [0.065, 0.065, 0.135], [0.6, 1.0], [0.0, 0.0, 0.0], x90, link=1),
        Superquadric("link2", [0.065, 0.065, 0.115], [0.6, 1.0], [0.0, -0.2, 0.0], x90, link=2),
        Superquadric("link3", [0.065, 0.065, 0.12], [0.6, 1.0], [0.08, 0.0, 0.0], x90, link=3),
        Superquadric("link4", [0.06, 0.06, 0.11], [0.6, 1.0], [-0.084, 0.115, 0.0], x90, link=4),
        Superquadric("link5", [0.04, 0.10, 0.025], [0.5, 0.6], [0.0, 0.09, -0.12], _rv([-10 * deg, 0.0, 0.0], x90), link=5),
        Superquadric("link6", [0.05, 0.05, 0.11], [0.6, 1.0], [0.088, -0.016, 0.0], x90, link=6),
        Superquadric("link6_wrist", [0.06, 0.06, 0.1], [0.5, 1.0], [0.0, 0.0, -0.04], link=6),
        Superquadric("hand_mount", [0.07, 0.03, 0.045], [0.5, 1.0], [0.02, 0.02, 0.09], hand, link=7),
        Superquadric("hand", [0.11, 0.05, 0.03], [0.3, 0.3], [0.0, 0.0, 0.13], hand, link=7),
    ]
    if full_envelope:
        sq += [Superquadric("link1_back", [0.065, 0.04, 0.10], [0.5, 1.0], [0.0, -0.035, -0.09], [20 * deg, 0.0, 0.0], link=1),
               Superquadric("link2_back", [0.065, 0.04, 0.08], [0.5, 1.0], [0.0, -0.07, 0.04], _rv([20 * deg, 0.0, 0.0], x90), link=2)]
    if with_camera:
        sq += [Superquadric("camera", [0.065, 0.03, 0.04], [0.2, 0.7], [0.04, -0.04, 0.14], hand_x90, link=7)]
    if with_finger:
        sq += [Superquadric("finger_left", [0.02, 0.015, 0.03], [0.2, 0.7], [0.01, 0.01, 0.19], hand_x90, link=7),
               Superquadric("finger_right", [0.02, 0.015, 0.03], [0.2, 0.7], [-0.01, -0.01, 0.19], hand_x90, link=7)]
    return sq


def superquadric_poses(kin: FR3Kinematics, shapes: list[Superquadric], q) -> np.ndarray:
    """[N, 4, 4] world poses of robot superquadrics at q."""
    links = kin.link_poses(q)
    return np.stack([(links[s.link - 1] if s.link > 0 else np.eye(4)) @ s.T_parent for s in shapes])
