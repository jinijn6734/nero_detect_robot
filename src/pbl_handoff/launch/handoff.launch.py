"""Explicit external configuration and stable state location; no robot driver."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("config", description="Absolute path to config/handoff.yaml"),
        DeclareLaunchArgument("state_path", description="Absolute stable NERO state YAML path; same-stem legacy JSON is preserved and imported"),
        Node(package="pbl_handoff", executable="nero_handoff", output="screen",
             parameters=[LaunchConfiguration("config"), {"state_path": LaunchConfiguration("state_path")}]),
    ])
