# SQ-CBF runtime: ROS 2 Jazzy, pinocchio + coal (kinematics, convex-hull distances), CasADi + OSQP (QP).
# docker build -t sq-cbf:latest docker/
FROM ros:jazzy-ros-base
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends python3-pip python3-venv ros-jazzy-rmw-cyclonedds-cpp \
      ros-jazzy-visualization-msgs && rm -rf /var/lib/apt/lists/*
# a venv that still sees the ROS python packages
RUN python3 -m venv --system-site-packages /opt/venv && /opt/venv/bin/pip install --no-cache-dir pin casadi pyyaml
ENV PATH=/opt/venv/bin:${PATH} PYTHONPATH=/sqcbf PYTHONUNBUFFERED=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
WORKDIR /sqcbf
