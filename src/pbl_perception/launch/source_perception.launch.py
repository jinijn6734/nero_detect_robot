"""Canonical RGB-D consumers; optional native-depth adapter and existing YOLO."""
from pathlib import Path
import math

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _setup(context):
    def value(name):
        return LaunchConfiguration(name).perform(context)

    def file_arg(name, optional=False):
        result = value(name)
        if optional and not result:
            return result
        if not Path(result).is_absolute() or not Path(result).is_file():
            raise ValueError(name + " must name an existing absolute file path")
        return result

    if value("dimensions_profile"):
        raise ValueError("dimensions_profile is retired: B/C/H dimensions are measured from RGB-D")
    params = file_arg("center_config")
    camera = file_arg("camera_profile", optional=True)
    yolo = file_arg("yolo_config", optional=True)
    if yolo:
        # Apply the same actual-model guard as offline replay before starting YOLO.
        from robot1.replay import read_inference_config
        read_inference_config(yolo)
    depth_unit = value("depth_unit_m")
    if depth_unit and (not math.isfinite(float(depth_unit)) or float(depth_unit) <= 0):
        raise ValueError("depth_unit_m must be verified finite positive meters per native ROS count")
    if depth_unit and not camera:
        raise ValueError("depth_unit_m requires camera_profile")
    if not value("calibration_source").strip() or value("calibration_source") == "unspecified":
        raise ValueError("calibration_source must identify measured calibration or synthetic evidence")
    if value("support_plane_verified").lower() not in ("true", "false"):
        raise ValueError("support_plane_verified must be true or false")
    if not math.isfinite(float(value("support_plane_z_m"))):
        raise ValueError("support_plane_z_m must be finite metres in work_frame")
    if value("support_plane_verified").lower() == "true" and not value("support_plane_source").strip():
        raise ValueError("verified support plane requires an explicit calibration/source identity")
    nodes = [Node(package="pbl_perception", executable="center_node", output="screen",
                  parameters=[params, {
                      "calibration_source": ParameterValue(value("calibration_source"), value_type=str),
                      "support_plane_verified": ParameterValue(LaunchConfiguration("support_plane_verified"), value_type=bool),
                      "support_plane_z_m": ParameterValue(LaunchConfiguration("support_plane_z_m"), value_type=float),
                      "support_plane_source": ParameterValue(value("support_plane_source"), value_type=str),
                      "use_sim_time": ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool),
                  }])]
    if camera:
        arguments = ["--camera", camera, "--input-prefix", value("input_prefix")]
        if depth_unit:
            arguments += ["--depth-unit-m", depth_unit]
        nodes.append(Node(package="robot1", executable="robot1-camera-adapter", output="screen",
                          arguments=arguments,
                          parameters=[{"use_sim_time": ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool)}]))
    if yolo:
        nodes.append(Node(package="yolo_ros", executable="yolo_node", name="yolo_node",
                          namespace="yolo", output="screen", parameters=[yolo, {
                              "use_sim_time": ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool),
                          }]))
    return nodes


def generate_launch_description():
    share = Path(get_package_share_directory("pbl_perception"))
    return LaunchDescription([
        DeclareLaunchArgument("dimensions_profile", default_value="", description="Retired; nonempty CAD profiles are rejected for B/C/H shape estimation"),
        DeclareLaunchArgument("calibration_source", description="Calibration ID/provenance; explicitly label simulation"),
        DeclareLaunchArgument("support_plane_verified", default_value="false", description="Attest the horizontal support plane is verified in work_frame"),
        DeclareLaunchArgument("support_plane_z_m", default_value="0.0", description="Verified support Z in metres; never inferred from shape class"),
        DeclareLaunchArgument("support_plane_source", default_value="", description="Support-plane measurement/calibration ID; synthetic_work_surface only for simulation"),
        DeclareLaunchArgument("center_config", default_value=str(share / "config/center.yaml")),
        DeclareLaunchArgument("camera_profile", default_value="", description="Optional measured native RGB/depth profile; starts adapter only"),
        DeclareLaunchArgument("input_prefix", default_value="/camera/camera"),
        DeclareLaunchArgument("depth_unit_m", default_value="", description="Verified native ROS 16UC1 meters/count; required for 16UC1, no guessed default"),
        DeclareLaunchArgument("yolo_config", default_value="", description="Optional existing yolo_node YAML with local ONNX path"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        OpaqueFunction(function=_setup),
    ])
