"""Interactive 3-D preview of a scene's superquadric setup: previews/<scene>.html (plotly, opens in a browser).

python -m sq_cbf.preview --scene cluttered_table [--cloud scan.npy|.npz|.ply] [--q q1 .. q7] [--out file.html]

Drawn in the robot base frame: the obstacle superquadrics (red: fixed in the world, orange: attached to an object, at
the object's start pose), the object meshes (.obj / ascii .ply, grey), the robot's superquadrics at q (blue) and
optionally a point cloud of the real scene, to check the setup against it.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from sq_cbf.config import load_config, load_setup
from sq_cbf.fr3 import FR3Kinematics, superquadric_poses
from sq_cbf.geometry import quat_xyzw_to_R
from sq_cbf.scene import ROOT
from sq_cbf.superquadric import mesh

READY_Q = [0.0, 0.2719, 0.0, -2.3990, 0.0, 2.6709, 0.7854]     # TCP 0.5 m in front of the base, hand down

HTML = """<!doctype html><html><head><meta charset="utf-8"><title>%(title)s</title>
<script src="https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"></script>
<style>html,body{margin:0;height:100%%;font-family:sans-serif}#p{width:100%%;height:100%%}</style></head><body><div id="p"></div><script>
Plotly.newPlot("p", %(data)s, {title: %(title_js)s, scene: {aspectmode: "data", xaxis: {title: "x [m]"}, yaxis: {title: "y [m]"},
zaxis: {title: "z [m]"}}, margin: {l: 0, r: 0, t: 40, b: 0}, legend: {groupclick: "toggleitem"}}, {responsive: true});
</script></body></html>"""


def _mesh_trace(v, f, T, color, opacity, name, group):
    v = v @ T[:3, :3].T + T[:3, 3]
    return {"type": "mesh3d", "x": v[:, 0].round(4).tolist(), "y": v[:, 1].round(4).tolist(), "z": v[:, 2].round(4).tolist(),
            "i": f[:, 0].tolist(), "j": f[:, 1].tolist(), "k": f[:, 2].tolist(), "color": color, "opacity": opacity,
            "name": name, "legendgroup": group, "showlegend": True, "hoverinfo": "name"}


def read_mesh(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and triangles of an ascii .obj or ascii .ply (no materials)."""
    with open(path, errors="ignore") as fh:
        lines = fh.read().splitlines()
    v, f = [], []
    if path.lower().endswith(".ply"):
        if not any(line.startswith("format ascii") for line in lines[:5]):
            raise ValueError(f"{path}: binary .ply is not supported, export ascii or .obj")
        nv = next(int(line.split()[-1]) for line in lines if line.startswith("element vertex"))
        nf = next((int(line.split()[-1]) for line in lines if line.startswith("element face")), 0)
        h = lines.index("end_header") + 1
        v = [[float(x) for x in line.split()[:3]] for line in lines[h:h + nv]]
        faces = [[int(x) for x in line.split()[1:1 + int(line.split()[0])]] for line in lines[h + nv:h + nv + nf]]
    else:
        faces = []
        for line in lines:
            if line.startswith("v "):
                v.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(t.split("/")[0]) for t in line.split()[1:]]
                faces.append([i - 1 if i > 0 else len(v) + i for i in idx])
    for idx in faces:
        f += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
    return np.asarray(v, dtype=float), np.asarray(f, dtype=int).reshape(-1, 3)


def read_cloud(path: str, max_points: int = 60000) -> np.ndarray:
    if path.endswith(".npy"):
        p = np.load(path)
    elif path.endswith(".npz"):
        z = np.load(path)
        p = z["points"] if "points" in z.files else z[z.files[0]]
    else:
        p = read_mesh(path)[0]
    p = np.asarray(p, dtype=float).reshape(-1, p.shape[-1])[:, :3]
    p = p[np.isfinite(p).all(1)]
    return p if len(p) <= max_points else p[np.random.default_rng(0).choice(len(p), max_points, replace=False)]


def build(scene: str, q, cloud_path: str | None) -> tuple[list[dict], dict]:
    setup = load_setup(scene, load_config())
    traces = []
    for s, row in zip(setup.obstacles, setup.initial_obstacle_states()):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = quat_xyzw_to_R(row[3:7]), row[:3]
        fixed = s.attach == "world"
        traces.append(_mesh_trace(*mesh(s.scale, s.exponent), T, "#d62728" if fixed else "#ff7f0e", 0.55,
                                  s.name if fixed else f"{s.name} @ {s.attach}", "obstacle superquadrics"))
    for o in setup.scene.get("objects") or []:
        path = o.get("mesh") and (o["mesh"] if os.path.isabs(o["mesh"]) else os.path.join(ROOT, o["mesh"]))
        if path and os.path.exists(path):
            v, f = read_mesh(path)
            traces.append(_mesh_trace(v * float(o.get("mesh_scale", 1.0)), f, setup.object_poses[o["name"]], "#7f7f7f", 0.9,
                                      f"{o['name']} (mesh)", "objects"))
    for s, T in zip(setup.robot, superquadric_poses(FR3Kinematics(), setup.robot, np.asarray(q, dtype=float))):
        traces.append(_mesh_trace(*mesh(s.scale, s.exponent, 16), T, "#1f77b4", 0.35, f"{s.name} (link {s.link})", "robot"))
    if cloud_path:
        p = read_cloud(cloud_path)
        traces.append({"type": "scatter3d", "mode": "markers", "x": p[:, 0].round(3).tolist(), "y": p[:, 1].round(3).tolist(),
                       "z": p[:, 2].round(3).tolist(), "marker": {"size": 1.2, "color": p[:, 2].round(3).tolist(), "colorscale": "Viridis"},
                       "name": f"cloud ({len(p)} pts)", "hoverinfo": "skip"})
    for axis, color in zip(np.eye(3) * 0.2, ("red", "green", "blue")):          # base frame, 20 cm axes
        traces.append({"type": "scatter3d", "mode": "lines", "x": [0, axis[0]], "y": [0, axis[1]], "z": [0, axis[2]],
                       "line": {"color": color, "width": 6}, "showlegend": False, "hoverinfo": "skip"})
    return traces, setup.scene


def main() -> None:
    ap = argparse.ArgumentParser(prog="sq_cbf.preview")
    ap.add_argument("--scene", required=True, help="name in scenes/ or a yaml path")
    ap.add_argument("--cloud", default=None, help="point cloud in the robot base frame (.npy [N, 3], .npz with 'points', ascii .ply)")
    ap.add_argument("--q", type=float, nargs=7, default=READY_Q, help="joint angles of the drawn robot")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    traces, scene = build(args.scene, args.q, args.cloud)
    out = args.out or os.path.join(ROOT, "previews", f"{scene['name']}.html")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    title = f"{scene['name']}: {len(scene['superquadrics'])} obstacle superquadrics"
    with open(out, "w") as f:
        f.write(HTML % {"title": title, "title_js": json.dumps(title), "data": json.dumps(traces)})
    print(out)


if __name__ == "__main__":
    main()
