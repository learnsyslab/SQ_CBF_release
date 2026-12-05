#!/usr/bin/env bash
# SQ-CBF in its Docker image (docker build -t sq-cbf:latest docker/).
#
#   scripts/run.sh up --scene cluttered_table [--viz] [--config my.yaml]   obstacle publisher + distance server + filter (+ RViz markers)
#   scripts/run.sh node <name> --scene cluttered_table                     one node: obstacle_publisher | distance_server | safety_filter | visualizer
#   scripts/run.sh sim --scene cluttered_table [--no-filter]               closed loop with a kinematic FR3 (examples/closed_loop.py)
#   scripts/run.sh preview --scene cluttered_table [--cloud scan.npy]      previews/cluttered_table.html: the superquadric setup in 3-D
#   scripts/run.sh scenes                                     list the scenes
#   scripts/run.sh import objects/sq/box.txt [--attach box]   superquadric decomposition -> scene file entries
#
# up / node join the robot's ROS graph: ROS_DOMAIN_ID (default 100), namespace NS (default /right), CYCLONEDDS_URI.
# sim runs on an isolated domain, never on the robot's graph; ISOLATED=1 puts up / node there too.
# DOCKER_ARGS: extra docker run arguments (e.g. --name, mounts of a config file). IMAGE: the image (sq-cbf:latest).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
run=(docker run --rm --init --network host --ipc host --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$ROOT:/sqcbf" -w /sqcbf ${DOCKER_ARGS:-})
isolated=(-e ROS_DOMAIN_ID=199 -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST)
robot=(-e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-100}" ${CYCLONEDDS_URI:+-e CYCLONEDDS_URI="$CYCLONEDDS_URI"})
if [ -n "${ISOLATED:-}" ]; then robot=("${isolated[@]}"); fi
img="${IMAGE:-sq-cbf:latest}"
ns=(--ros-args -r "__ns:=${NS:-/right}")
cmd="${1:-}"; shift || true
case "$cmd" in
  up)
    nodes=(obstacle_publisher distance_server safety_filter); args=()
    for a in "$@"; do if [ "$a" = --viz ]; then nodes+=(visualizer); else args+=("$a"); fi; done
    exec "${run[@]}" "${robot[@]}" "$img" bash -c '
      trap "kill 0" INT TERM EXIT
      nodes=($1); shift
      for n in "${nodes[@]}"; do python -m "sq_cbf.nodes.$n" "$@" & done
      wait -n' _ "${nodes[*]}" "${args[@]}" "${ns[@]}" ;;
  node) n="$1"; shift; exec "${run[@]}" "${robot[@]}" "$img" python -m "sq_cbf.nodes.$n" "$@" "${ns[@]}" ;;
  sim) exec "${run[@]}" "${isolated[@]}" "$img" python examples/closed_loop.py "$@" ;;
  preview) exec "${run[@]}" "$img" python -m sq_cbf.preview "$@" ;;
  scenes) exec "${run[@]}" "$img" python -m sq_cbf.scene list ;;
  import) exec "${run[@]}" "$img" python -m sq_cbf.scene import "$@" ;;
  *) sed -n 2,15p "${BASH_SOURCE[0]}"; exit 1 ;;
esac
