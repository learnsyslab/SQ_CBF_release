"""Scene files: the obstacle superquadrics of a setup and the rigid objects they are attached to.

scenes/<name>.yaml (all poses in the robot base frame, rotations as rotation vectors):

  objects:          # rigid objects whose pose is tracked from outside (object_states topic)
    - {name: box, mesh: objects/box.obj, pose: [x, y, z, rx, ry, rz]}     # pose: start pose, until the first tracked one
  superquadrics:    # list order = obstacle order of every node
    - {name: shelf, attach: world, position: [x, y, z], rotation: [rx, ry, rz], scale: [a, b, c], exponent: [e1, e2]}
    - {name: box_body, attach: box, ...}          # position / rotation in the object frame; follows the object

python -m sq_cbf.scene list                                  the scenes and their superquadrics
python -m sq_cbf.scene import objects/sq/box.txt [--attach box]   superquadric decomposition -> scene file entries
"""
from __future__ import annotations

import glob
import os
import re
import sys

import numpy as np
import yaml

from sq_cbf.geometry import R_to_quat_xyzw, pose6_to_T
from sq_cbf.superquadric import Superquadric

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def scene_path(scene: str) -> str:
    """``scene``: a name in scenes/, or the path of a yaml file (absolute, or relative to the working directory or to
    the repository)."""
    for path in (scene, os.path.join(ROOT, scene)):
        if os.path.isfile(path):
            return path
    path = os.path.join(ROOT, "scenes", scene + ".yaml")
    if not os.path.isfile(path):
        have = sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(ROOT, "scenes", "*.yaml")))
        raise FileNotFoundError(f"scene '{scene}': no file {path}; scenes: {', '.join(have)}")
    return path


def load_scene(scene: str) -> dict:
    """The scene file as a dict (``name`` defaults to the file name)."""
    path = scene_path(scene)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    cfg.setdefault("name", os.path.splitext(os.path.basename(path))[0])
    return cfg


def object_start_poses(scene_cfg: dict) -> dict[str, np.ndarray]:
    return {o["name"]: pose6_to_T(o.get("pose", [0.0] * 6)) for o in scene_cfg.get("objects") or []}


def obstacle_superquadrics(scene_cfg: dict) -> list[Superquadric]:
    objects = {o["name"] for o in scene_cfg.get("objects") or []}
    out = []
    for s in scene_cfg.get("superquadrics") or []:
        attach = s.get("attach", "world")
        if attach != "world" and attach not in objects:
            raise ValueError(f"superquadric '{s['name']}': attach '{attach}' is neither 'world' nor an object of the scene")
        if any(o.name == s["name"] for o in out):
            raise ValueError(f"superquadric name '{s['name']}' is used twice")
        out.append(Superquadric(s["name"], s["scale"], s["exponent"], s["position"], s.get("rotation", [0.0] * 3), attach=attach))
    return out


def world_states(obstacles: list[Superquadric], object_poses: dict[str, np.ndarray],
                 object_twists: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """[N, 13] rows [p, q_xyzw, v, w] of the obstacle superquadrics in the world: pose, velocity of the superquadric's
    own origin, angular velocity (the layout of the obstacle_shape_states topic). ``object_twists``: name -> [v of the
    object origin, w] in the world frame; a missing object is at rest."""
    rows = np.zeros((len(obstacles), 13))
    for i, s in enumerate(obstacles):
        v, w = np.zeros(3), np.zeros(3)
        if s.attach == "world":
            T = s.T_parent
        else:
            T_obj = np.asarray(object_poses[s.attach], dtype=float)
            T = T_obj @ s.T_parent
            if object_twists and s.attach in object_twists:
                twist = np.asarray(object_twists[s.attach], dtype=float)
                w = twist[3:]
                v = twist[:3] + np.cross(w, T[:3, 3] - T_obj[:3, 3])
        rows[i] = np.concatenate([T[:3, 3], R_to_quat_xyzw(T[:3, :3]), v, w])
    return rows


def parse_superquadric_file(text: str) -> list[dict]:
    """objects/sq/*.txt (superquadric decomposition of an object): blocks 'Superquadric k:' with center, scales,
    exponents and rotation (a rotation vector), in the object frame."""
    def vec(key, block):
        return [float(x) for x in re.search(key + r":\s*\[([^\]]*)\]", block).group(1).split(",")]
    return [{"position": vec("center", b), "rotation": vec("rotation", b), "scale": vec("scales", b), "exponent": vec("exponents", b)}
            for b in re.split(r"Superquadric\s+\d+:", text)[1:]]


def main() -> None:
    args = sys.argv[1:]
    if args[:1] == ["list"]:
        for path in sorted(glob.glob(os.path.join(ROOT, "scenes", "*.yaml"))):
            cfg = load_scene(path)
            print(f"{cfg['name']}: " + ", ".join(f"{s.name}@{s.attach}" for s in obstacle_superquadrics(cfg)))
    elif args[:1] == ["import"] and len(args) >= 2:
        attach = args[args.index("--attach") + 1] if "--attach" in args else "world"
        stem = os.path.splitext(os.path.basename(args[1]))[0]
        with open(args[1]) as f:
            for k, s in enumerate(parse_superquadric_file(f.read())):
                print(f"  - {{name: {stem}_{k}, attach: {attach}, position: {s['position']}, rotation: {s['rotation']}, "
                      f"scale: {s['scale']}, exponent: {s['exponent']}}}")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
