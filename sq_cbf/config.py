"""Parameters (config/default.yaml, optionally overridden) and the superquadrics of a run."""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

import numpy as np
import yaml

from sq_cbf.fr3 import robot_superquadrics
from sq_cbf.scene import ROOT, load_scene, object_start_poses, obstacle_superquadrics, world_states
from sq_cbf.superquadric import Superquadric

DEFAULT = os.path.join(ROOT, "config", "default.yaml")


def _merge(base: dict, override: dict, path: str = "") -> dict:
    out = dict(base)
    for k, v in override.items():
        if k not in base:
            raise KeyError(f"unknown parameter '{path}{k}' (see {DEFAULT})")
        out[k] = _merge(base[k], v, f"{path}{k}.") if isinstance(base[k], dict) and isinstance(v, dict) else v
    return out


def load_config(path: str | None = None) -> dict:
    """config/default.yaml, with the values of ``path`` (a partial yaml of the same layout) merged over it."""
    with open(DEFAULT) as f:
        cfg = yaml.safe_load(f)
    if path:
        with open(path) as f:
            cfg = _merge(cfg, yaml.safe_load(f) or {})
    return cfg


@dataclass
class Setup:
    """The superquadrics of a run. Shape ids: robot superquadrics first, then the scene's obstacles, in list order;
    every node of a run must use the same scene and robot options."""
    robot: list[Superquadric]
    obstacles: list[Superquadric]
    object_poses: dict[str, np.ndarray]           # start poses of the scene's objects
    scene: dict

    @property
    def shapes(self) -> list[Superquadric]:
        return self.robot + self.obstacles

    def initial_obstacle_states(self) -> np.ndarray:
        return world_states(self.obstacles, self.object_poses)


def load_setup(scene: str, cfg: dict) -> Setup:
    scene_cfg = load_scene(scene)
    obstacles = obstacle_superquadrics(scene_cfg)
    if not obstacles:
        raise ValueError(f"scene '{scene}' has no superquadrics")
    return Setup(robot_superquadrics(**cfg["robot"]), obstacles, object_start_poses(scene_cfg), scene_cfg)


def node_args(prog: str) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog=prog)
    ap.add_argument("--scene", required=True, help="name in scenes/ or a yaml path; every node of a run takes the same scene")
    ap.add_argument("--config", default=None, help="yaml merged over config/default.yaml")
    args, _ = ap.parse_known_args()          # the rest is for ROS (--ros-args ...)
    return args
