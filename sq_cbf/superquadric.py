"""Superquadrics: description, surface sampling, meshes, convex hulls.

A superquadric with semi-axes (a, b, c) and exponents (e1, e2) is the set F(x) <= 1 of
    F(x, y, z) = (|x/a|^(2/e2) + |y/b|^(2/e2))^(e2/e1) + |z/c|^(2/e1)
in its own frame: e1 shapes the profile along z, e2 the xy cross-section (1: ellipsoid, -> 0: box).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sq_cbf.geometry import transform


@dataclass
class Superquadric:
    """``position`` / ``rotation`` (rotation vector) place the superquadric in its parent frame: the robot link
    ``link`` (0: robot base) for a robot superquadric, the world or the object ``attach`` for an obstacle."""
    name: str
    scale: np.ndarray
    exponent: np.ndarray
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rotation: np.ndarray = field(default_factory=lambda: np.zeros(3))
    link: int = 0
    attach: str = "world"

    def __post_init__(self):
        self.scale = np.asarray(self.scale, dtype=float).reshape(3)
        self.exponent = np.asarray(self.exponent, dtype=float).reshape(2)
        self.position = np.asarray(self.position, dtype=float).reshape(3)
        self.rotation = np.asarray(self.rotation, dtype=float).reshape(3)

    @property
    def T_parent(self) -> np.ndarray:
        """Pose in the parent frame (4x4)."""
        return transform(self.rotation, self.position)


def _spow(x, e):
    return np.sign(x) * np.abs(x) ** e


def surface_grid(scale, exponent, n_eta: int, n_omega: int) -> np.ndarray:
    """[n_eta, n_omega, 3] surface points in the superquadric frame; eta in [-pi/2, pi/2] (latitude), omega in
    [-pi, pi] (longitude)."""
    (a, b, c), (e1, e2) = np.asarray(scale, dtype=float), np.asarray(exponent, dtype=float)
    eta, omega = np.meshgrid(np.linspace(-np.pi / 2, np.pi / 2, n_eta), np.linspace(-np.pi, np.pi, n_omega), indexing="ij")
    return np.stack([a * _spow(np.cos(eta), e1) * _spow(np.cos(omega), e2),
                     b * _spow(np.cos(eta), e1) * _spow(np.sin(omega), e2),
                     c * _spow(np.sin(eta), e1)], axis=-1)


def mesh(scale, exponent, res: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Triangle mesh (vertices [res^2, 3], triangles [2 (res-1)^2, 3]) in the superquadric frame."""
    v = surface_grid(scale, exponent, res, res).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(res - 1), np.arange(res - 1), indexing="ij")
    v0 = (i * res + j).ravel()
    f = np.concatenate([np.stack([v0, v0 + 1, v0 + res], 1), np.stack([v0 + 1, v0 + res + 1, v0 + res], 1)])
    return v, f


def inside_outside(points, scale, exponent) -> np.ndarray:
    """F of points [N, 3] given in the superquadric frame: < 1 inside, 1 on the surface, > 1 outside."""
    (e1, e2), p = np.asarray(exponent, dtype=float), np.abs(np.asarray(points, dtype=float) / np.asarray(scale, dtype=float))
    return (p[:, 0] ** (2 / e2) + p[:, 1] ** (2 / e2)) ** (e2 / e1) + p[:, 2] ** (2 / e1)


def convex_hull(scale, exponent, resolution: int = 101):
    """coal.Convex hull of resolution x resolution surface samples (the shape the distance queries use)."""
    import coal
    pts = coal.StdVec_Vec3s()
    pts.extend(surface_grid(scale, exponent, resolution, resolution).reshape(-1, 3))
    return coal.Convex.convexHull(pts, True, None)
