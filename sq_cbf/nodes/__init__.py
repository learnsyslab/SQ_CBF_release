"""ROS 2 nodes of SQ-CBF: python -m sq_cbf.nodes.<name> --scene <scene> [--config <yaml>] [--ros-args ...]"""
from __future__ import annotations


def run(node_type, prog: str) -> None:
    """Start ``node_type(setup, cfg)`` for the --scene / --config of the command line and spin it until shutdown."""
    import rclpy
    from rclpy.executors import ExternalShutdownException

    from sq_cbf.config import load_config, load_setup, node_args

    args = node_args(prog)
    cfg = load_config(args.config)
    setup = load_setup(args.scene, cfg)
    rclpy.init()
    node = node_type(setup, cfg)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if hasattr(node, "close"):
            node.close()
        node.destroy_node()
        rclpy.try_shutdown()
