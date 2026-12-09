"""Canonical RGB-D consumers; optional native-depth adapter and existing YOLO."""
from pathlib import Path
import math
import yaml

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
    if value("start_camera_adapter").lower() not in ("true", "false"):
        raise ValueError("start_camera_adapter must be true or false")
    support_profile = value("support_plane_profile")
    if support_profile and not Path(support_profile).is_absolute():
        raise ValueError("support_plane_profile must be an absolute YAML profile path")
    yolo = file_arg("yolo_config", optional=True)
    if yolo:
        # Apply the same actual-model guard as offline replay before starting YOLO.
        from robot1.replay import read_inference_config
        read_inference_config(yolo)
        yolo_params = yaml.safe_load(Path(yolo).read_text())["/yolo/yolo_node"]["ros__parameters"]
        if "detection3d" in yolo_params.get("plugins", []):
            center_params = yaml.safe_load(Path(params).read_text())["/pbl_center_node"]["ros__parameters"]
            if yolo_params["detection3d"]["target_frame"] != center_params.get("work_frame", "work_surface"):
                raise ValueError("YOLO 3D target_frame must match the configured center work_frame")
    depth_unit = value("depth_unit_m")
    if depth_unit and (not math.isfinite(float(depth_unit)) or float(depth_unit) <= 0):
        raise ValueError("depth_unit_m must be verified finite positive meters per native ROS count")
    if depth_unit and not camera:
        raise ValueError("depth_unit_m requires camera_profile")
    if value("support_plane_verified").lower() not in ("true", "false"):
        raise ValueError("support_plane_verified must be true or false")
    if not math.isfinite(float(value("support_plane_z_m"))):
        raise ValueError("support_plane_z_m must be finite metres in work_frame")
    if (value("support_plane_verified").lower() == "true" and not support_profile
            and not value("support_plane_source").strip()):
        raise ValueError("verified support plane requires an explicit calibration/source identity")
    nodes = [Node(package="pbl_perception", executable="center_node", output="screen",
                  parameters=[params, {
                      "calibration_source": ParameterValue(value("calibration_source"), value_type=str),
                      "support_plane_verified": ParameterValue(LaunchConfiguration("support_plane_verified"), value_type=bool),
                      "support_plane_z_m": ParameterValue(LaunchConfiguration("support_plane_z_m"), value_type=float),
                      "support_plane_source": ParameterValue(value("support_plane_source"), value_type=str),
                      "support_plane_profile": ParameterValue(support_profile, value_type=str),
                      "camera_profile": ParameterValue(camera, value_type=str),
                      "allow_synthetic_support_plane": ParameterValue(LaunchConfiguration("allow_synthetic_support_plane"), value_type=bool),
                      "use_sim_time": ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool),
                  }])]
    if camera and value("start_camera_adapter").lower() == "true":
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
        DeclareLaunchArgument("calibration_source", default_value="unspecified", description="Measured calibration ID; absent evidence keeps observations NOT_READY"),
        DeclareLaunchArgument("support_plane_verified", default_value="false", description="Attest the horizontal support plane is verified in work_frame"),
        DeclareLaunchArgument("support_plane_z_m", default_value="0.0", description="Verified support Z in metres; never inferred from shape class"),
        DeclareLaunchArgument("support_plane_source", default_value="", description="Support-plane measurement/calibration ID; synthetic_work_surface only for simulation"),
        DeclareLaunchArgument("support_plane_profile", default_value="", description="A-validated empty-board RANSAC YAML; checks actual K/grid/TF before geometry"),
        DeclareLaunchArgument("allow_synthetic_support_plane", default_value="false", description="Explicitly allow synthetic plane evidence for offline/simulation only"),
        DeclareLaunchArgument("center_config", default_value=str(share / "config/center.yaml")),
        DeclareLaunchArgument("camera_profile", default_value="", description="Camera context for plane validation and optional native-depth adapter"),
        DeclareLaunchArgument("start_camera_adapter", default_value="true", description="False when canonical RGB-D is already published; still validates camera profile"),
        DeclareLaunchArgument("input_prefix", default_value="/camera/camera"),
        DeclareLaunchArgument("depth_unit_m", default_value="", description="Verified native ROS 16UC1 meters/count; required for 16UC1, no guessed default"),
        DeclareLaunchArgument("yolo_config", default_value="", description="Optional existing yolo_node YAML with local ONNX path"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        OpaqueFunction(function=_setup),
    ])
