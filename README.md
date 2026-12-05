<div align="center">

# SQ-CBF: Signed Distance Functions for Reliable Superquadric-Based Safety Filtering

[![IEEE RA-L](https://img.shields.io/badge/IEEE%20RA--L-2026-blue)](https://learnsyslab.github.io/SQ-CBF/)
[![arXiv](https://img.shields.io/badge/arXiv-2602.11049-b31b1b.svg)](https://arxiv.org/abs/2602.11049)
[![Website](https://img.shields.io/badge/Website-Project%20Page-2ea44f)](https://learnsyslab.github.io/SQ-CBF/)
[![Video](https://img.shields.io/badge/Video-Watch-red)](http://tiny.cc/sq-cbf)
[![ROS 2 Jazzy](https://img.shields.io/badge/ROS%202-Jazzy-22314E.svg)](https://docs.ros.org/en/jazzy/)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

Official implementation of _SQ-CBF: Signed Distance Functions for Reliable Superquadric-Based Safety Filtering_ for
the Franka Research 3, as ROS 2 nodes: a safety filter that certifies the joint velocity of any reference controller
against static and moving obstacles described by superquadrics.

<p align="center"><img src=".github/images/overview.jpg" alt="SQ-CBF overview" width="65%"></p>

_The robot (blue) and the obstacles (red) are modelled as superquadrics. Signed distances between them come from
GJK/EPA, their gradients in closed form; an SDF-based CBF-QP modifies the command of an uncertified policy
(teleoperation or a planner) only when safety is at risk._

## News

- **2026-12-04** Code release.
- **2026-10-14** Accepted to IEEE Robotics and Automation Letters (RA-L), to be presented at ICRA 2027 in Seoul.
- **2026-10-10** Revised paper (v2) on [arXiv](https://arxiv.org/abs/2602.11049).
- **2026-02-25** Accepted for an oral presentation at the German Robotics Conference (GRC) 2026 in Cologne.
- **2026-02-11** Paper on [arXiv](https://arxiv.org/abs/2602.11049v1).

## Quick start

- Install [Docker](https://docs.docker.com/engine/install/) and build the image (ROS 2 Jazzy, pinocchio / coal, CasADi):
    ```bash
    git clone https://github.com/learnsyslab/SQ_CBF_release.git
    cd SQ_CBF_release
    docker build -t sq-cbf:latest docker/
    ```

- Run the filter in closed loop with a kinematic FR3 (no robot needed, isolated ROS domain). A joint-space P controller
  drives the arm into the obstacles; the filter stops it at the safety margin:
    ```bash
    scripts/run.sh sim --scene three_bars                # with the filter
    scripts/run.sh sim --scene three_bars --no-filter    # the reference controller alone
    scripts/run.sh sim --scene examples/scenes/moving_box.yaml --object-speed 0 0.15 0    # an approaching box
    ```

- Inspect a scene in 3-D (robot and obstacle superquadrics, optionally a point cloud of the real scene):
    ```bash
    scripts/run.sh preview --scene cluttered_table [--cloud scan.npy]    # writes previews/cluttered_table.html
    ```

Without Docker: in a ROS 2 Jazzy environment, `pip install -e .` and run the nodes with
`python -m sq_cbf.nodes.<node> --scene <scene>`.

### Run on the robot

```bash
scripts/run.sh up --scene cluttered_table [--viz] [--config my.yaml]
```

starts the obstacle publisher, the distance server and the safety filter (and RViz markers with `--viz`) on the robot's
ROS graph: `ROS_DOMAIN_ID` (default 100), namespace `NS` (default `/right`), `CYCLONEDDS_URI` if set.
`scripts/run.sh node <name> --scene <scene>` starts a single node. The reference controller publishes its joint
velocity on `target_joint_uncertified`, the robot's joint velocity interface listens to `target_joint`, and an object
tracker (e.g. [FoundationPose](https://github.com/NVlabs/FoundationPose)) feeds the poses of moving objects on
`object_states`.

```
reference controller ── target_joint_uncertified ──────────────────────▶ safety_filter ── target_joint ──▶ robot
robot ── joint_states ──────────────────────────────────▶ distance_server, safety_filter
object tracker ── object_states ──▶ obstacle_publisher ── obstacle_shape_states ──▶ distance_server, safety_filter
                                                 distance_server ── sdf_components ──▶ safety_filter
```

| topic | type | content |
|---|---|---|
| `joint_states` | `sensor_msgs/JointState` | robot joint positions |
| `target_joint_uncertified` | `sensor_msgs/JointState` | `velocity[0:7]`: the reference controller's joint velocity |
| `target_joint` | `sensor_msgs/JointState` | the same message with the certified velocity |
| `object_states` | `std_msgs/Float64MultiArray` | 13 values per scene object, in scene file order: position, quaternion (x, y, z, w), linear velocity of the object origin, angular velocity; a NaN row keeps the last pose |
| `obstacle_shape_states` | `std_msgs/Float64MultiArray` | 13 values per obstacle superquadric (same layout) |
| `sdf_components` | `std_msgs/Float64MultiArray` | stamp, distances [N], gradients [N, 2, 6] |
| `penetration_flag` | `std_msgs/Bool` | some distance below -1 mm |
| `sq_markers` | `visualization_msgs/MarkerArray` | robot and obstacle superquadrics for RViz |

All poses are in the robot base frame (`fr3_link0`). The filter commands zero velocity when the QP has no solution
and when one of its inputs is older than `filter.input_timeout_s`.

### Scenes

| scene | content |
|---|---|
| `cluttered_table` | the cluttered tabletop of the paper (figure above): table, box, first-aid kit, shelf, laptop, spray bottle |
| `three_bars` | three vertical bars in front of the robot |
| `moving_bar` | a bar moved through the workspace, its pose and twist from an external tracker |
| `examples/scenes/moving_box.yaml`, `moving_basket.yaml` | demo scenes for `sim --object-speed` |

A scene file lists rigid objects and their superquadrics; rotations are rotation vectors, poses are in the robot base
frame:

```yaml
objects:                     # rigid objects; pose: start pose, followed until the first tracked pose
  - {name: laptop, pose: [x, y, z, rx, ry, rz]}
superquadrics:               # list order = obstacle order on every topic
  - {name: shelf, attach: world, position: [x, y, z], rotation: [rx, ry, rz], scale: [a, b, c], exponent: [e1, e2]}
  - {name: laptop_0, attach: laptop, position: [...], rotation: [...], scale: [...], exponent: [...]}   # in the object frame
```

`scale` are the semi-axes along the superquadric's x, y, z axes; `exponent` `[e1, e2]` shapes the profile along z and
the cross-section (1: ellipsoid, towards 0: box). [`objects/sq/`](objects/sq) holds superquadric decompositions of
the objects used in the experiments; `scripts/run.sh import objects/sq/laptop.txt --attach laptop` turns one into scene
entries. Shapes are fixed for a run: all nodes take the same `--scene` and `--config`.

### Configuration

All parameters are documented in [`config/default.yaml`](config/default.yaml): the robot's superquadrics (optional wrist
camera and fingers), rates, distance workers and convex hull resolution, class-K functions and safety margin, cost
weighting, soft constraints, the manipulability CBF, the input timeout and the topic names. `--config my.yaml`
overrides any subset of them (unknown keys are refused).

## Closed-loop results

`scripts/run.sh sim` (kinematic FR3, joint-space P controller as reference, safety margin `offset_sdf_m` = 1 cm),
smallest robot-obstacle distance over the run:

| scene | reference alone | with SQ-CBF |
|---|---|---|
| `cluttered_table`, goal reaching into the shelf (`--goal -0.5 0.5 0 -2.0 0 2.5 0.785`) | 1.9 cm penetration | 1.0 cm |
| `three_bars` | 9.0 cm penetration | 1.0 cm |
| box approaching at 0.15 m/s (`moving_box.yaml`) | 11.7 cm penetration | 1.5 cm |
| basket of five superquadrics approaching at 0.05 m/s (`moving_basket.yaml`) | 2.2 cm penetration | 1.4 cm |

The filter needs about 0.4 ms per cycle for 55 superquadric pairs with the manipulability CBF; the distances are
computed in parallel by the distance server.

## Code outline

```
sq_cbf/
  geometry.py         rotations (rotation vectors), SO(3) Jacobians, twist -> pose rate
  superquadric.py     superquadric description, surface samples, meshes, convex hulls
  fr3.py              FR3 kinematics (product of exponentials), joint limits, the robot's superquadrics
  distance.py         signed distance (coal GJK/EPA) and its closed-form pose gradients for a superquadric pair
  cbf.py              class-K functions and the CBF-QP (CasADi + OSQP)
  scene.py            scene files, world states of attached superquadrics
  config.py           parameters and the superquadric setup of a run
  preview.py          3-D html preview of a scene
  nodes/              ROS 2 nodes: obstacle_publisher, distance_server, safety_filter, visualizer
config/default.yaml   parameters
scenes/               obstacle setups of the experiments
objects/              object meshes and superquadric decompositions (sq/)
examples/             closed-loop demo with a kinematic FR3
docker/, scripts/     Docker image and the run.sh entry point
```

## Citation

If you find this work useful, please consider citing our paper:

```bibtex
@article{zhao2026sqcbfsigneddistancefunctions,
      title={SQ-CBF: Signed Distance Functions for Reliable Superquadric-Based Safety Filtering},
      author={Haocheng Zhao and Lukas Brunke and Oliver Lagerquist and Siqi Zhou and Angela P. Schoellig},
      year={2026},
      journal={IEEE Robotics and Automation Letters (RA-L)}
}
```

## License

MIT, see [LICENSE](LICENSE).
