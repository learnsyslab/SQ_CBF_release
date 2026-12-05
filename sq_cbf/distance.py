"""Signed distance between two superquadrics and its gradient w.r.t. both poses.

Each superquadric is replaced by the convex hull of surface samples; coal (GJK / EPA) gives the signed distance d and
the witness points x_a, x_b. With n = sign(d) (x_a - x_b) / |x_a - x_b| and a pose (p, phi), R = exp(phi), moving the
witness point x = p + R x_local:

    dd/d(p_b, phi_b) = [-n, n^T R_b [x_b,local]x J_r(phi_b)],   dd/d(p_a, phi_a) likewise with -n.
"""
from __future__ import annotations

import numpy as np
import pinocchio as pin

from sq_cbf.geometry import R_to_rotvec, right_jacobian
from sq_cbf.superquadric import Superquadric, convex_hull


def collision_pairs(robot: list[Superquadric], n_obstacles: int, self_collision: bool = False) -> list[tuple[int, int]]:
    """Shape id pairs (i, j), i < j (robot superquadrics first, then the obstacles): every robot superquadric that moves
    with the joints against every obstacle, and with ``self_collision`` the robot superquadric pairs of which at least
    one moves. Superquadrics on the fixed base cannot change their distance to anything, so their pairs carry no
    constraint."""
    n = len(robot)
    moves = [s.link > 0 for s in robot]
    return [(i, j) for i in range(n) for j in range(i + 1, n + n_obstacles)
            if (j >= n and moves[i]) or (j < n and self_collision and (moves[i] or moves[j]))]


def _pose_gradient(n: np.ndarray, T: np.ndarray, x_world: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    x_local = R.T @ (x_world - T[:3, 3])
    return np.concatenate([-n, n @ R @ pin.skew(x_local) @ right_jacobian(R_to_rotvec(R))])


class DistanceModel:
    def __init__(self, shapes: list[Superquadric], resolution: int = 101, ids=None):
        """Convex hulls of ``shapes`` (only those in ``ids`` if given)."""
        import coal
        self._coal = coal
        self.hulls = {i: convex_hull(s.scale, s.exponent, resolution) for i, s in enumerate(shapes) if ids is None or i in ids}
        self._request, self._result = coal.DistanceRequest(), coal.DistanceResult()

    def __call__(self, a: int, b: int, T_a: np.ndarray, T_b: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Signed distance of shapes a and b at world poses T_a, T_b (4x4), and its gradients [6] w.r.t. (p_a, phi_a)
        and (p_b, phi_b)."""
        coal = self._coal
        self._result.clear()
        coal.distance(self.hulls[a], coal.Transform3s(T_a[:3, :3], T_a[:3, 3]),
                      self.hulls[b], coal.Transform3s(T_b[:3, :3], T_b[:3, 3]), self._request, self._result)
        d = self._result.min_distance
        x_a, x_b = np.array(self._result.getNearestPoint1()), np.array(self._result.getNearestPoint2())
        n = np.sign(d) * (x_a - x_b) / (np.linalg.norm(x_a - x_b) + 1e-12)
        return d, _pose_gradient(-n, T_a, x_a), _pose_gradient(n, T_b, x_b)
