"""Rotations and rigid transforms. Rotations are rotation vectors (axis * angle) throughout; twists are [v, w]."""
from __future__ import annotations

import numpy as np
import pinocchio as pin


def rotvec_to_R(rotvec) -> np.ndarray:
    return pin.exp3(np.asarray(rotvec, dtype=float).reshape(3))


def R_to_rotvec(R) -> np.ndarray:
    return pin.log3(np.asarray(R, dtype=float))


def quat_xyzw_to_R(q) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    return pin.Quaternion(q / np.linalg.norm(q)).toRotationMatrix()


def R_to_quat_xyzw(R) -> np.ndarray:
    return pin.Quaternion(np.asarray(R, dtype=float)).coeffs().copy()


def transform(rotvec, position) -> np.ndarray:
    """4x4 homogeneous transform from a rotation vector and a translation."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rotvec_to_R(rotvec), position
    return T


def pose6_to_T(pose6) -> np.ndarray:
    """[x, y, z, rx, ry, rz] -> 4x4."""
    pose6 = np.asarray(pose6, dtype=float)
    return transform(pose6[3:6], pose6[:3])


def right_jacobian(rotvec) -> np.ndarray:
    """Right Jacobian of SO(3): d exp(phi + dphi) = exp(phi) exp(J_r(phi) dphi)."""
    return pin.Jexp3(np.asarray(rotvec, dtype=float).reshape(3))


def twist_to_pose_rate(position, R) -> np.ndarray:
    """6x6 map from a spatial twist [v, w] (v: velocity of the point at the world origin) to the rate [p_dot, phi_dot]
    of a frame at ``position`` with rotation ``R = exp(phi)``: p_dot = v + w x p, phi_dot = J_l(phi)^-1 w."""
    X = np.eye(6)
    X[:3, 3:] = -pin.skew(np.asarray(position, dtype=float))
    X[3:, 3:] = pin.Jlog3(np.asarray(R, dtype=float)).T          # J_l^-1(phi) = J_r^-1(phi)^T
    return X
