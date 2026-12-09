"""Inspect global Humble, plain-Python learning and the isolated MuJoCo environment."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

try:
    import yaml
except ImportError:
    print("status: NOT_READY\nerror: diagnostic interpreter needs python3-yaml")
    sys.exit(1)


PROJECT = Path(__file__).resolve().parents[3]
def module_from_prefix(filename, prefix):
    """Bind Python import provenance to the selected regular colcon install."""
    return bool(filename and prefix and Path(filename).is_relative_to(Path(prefix)))


PROBE = r'''
import importlib, importlib.metadata, importlib.util, os, site, subprocess, sys, sysconfig
import xml.etree.ElementTree as ET
from pathlib import Path
try:
    import yaml
except ImportError:
    print("status: NOT_READY\nerror: selected interpreter needs PyYAML")
    sys.exit(0)
mode, avsim, project, yolo_install = sys.argv[1:5]
environment = {key: os.environ.get(key) for key in (
    "ROS_DISTRO", "ROS_VERSION", "PYTHONPATH", "PYTHONHOME", "PYTHONNOUSERSITE",
    "VIRTUAL_ENV", "CONDA_PREFIX", "AMENT_PREFIX_PATH", "LD_LIBRARY_PATH")}
report = dict(interpreter=dict(executable=sys.executable, version=sys.version.split()[0],
    prefix=sys.prefix, base_prefix=sys.base_prefix, soabi=sysconfig.get_config_var("SOABI"),
    user_site_enabled=site.ENABLE_USER_SITE), environment=environment,
    sys_path=sys.path, modules={}, packages={}, functions={}, native_libraries={},
    optional_native_libraries={}, warnings=[])
if mode == "ros":
    modules = ("numpy cv2 scipy yaml rclpy rosbag2_py sensor_msgs.msg geometry_msgs.msg "
        "std_msgs.msg builtin_interfaces.msg action_msgs.msg tf2_msgs.msg tf2_ros "
        "message_filters cv_bridge rosidl_runtime_py launch launch_ros ament_index_python "
        "yolo_msgs.msg pbl_interfaces.msg pbl_interfaces.srv pbl_interfaces.action "
        "robot1.center robot1.camera_adapter robot1.score_centers pbl_perception.node "
        "pbl_handoff.node").split()
    if avsim:
        modules += ("team_07.driver team_07.record_yolo team_07.yolo_launch av_sim_bringup "
                    "ros_tcp_endpoint ackermann_msgs.msg nav_msgs.msg").split()
elif mode == "learning":
    modules = "ultralytics torch torchvision onnx onnxruntime cv2 PIL yaml scipy".split()
else:
    modules = "mujoco glfw OpenGL numpy cv2 scipy yaml".split()
for name in modules:
    try:
        if name == "ultralytics":
            distribution = importlib.metadata.distribution(name)
            item = dict(ok=True, version=distribution.version,
                        file=str(distribution.locate_file("")), method="metadata_only_no_import")
        else:
            module = importlib.import_module(name)
            item = dict(ok=True, file=getattr(module, "__file__", None),
                        version=str(getattr(module, "__version__", "unknown")))
        report["modules"][name] = item
    except Exception as error:
        report["modules"][name] = dict(ok=False, error=f"{type(error).__name__}: {error}")
if mode == "ros":
    contract = dict(global_interpreter=(Path(sys.executable).samefile("/usr/bin/python3") and
        sys.prefix == sys.base_prefix == "/usr"), python_3_10=sys.version_info[:2] == (3, 10),
        humble=environment["ROS_DISTRO"] == "humble", ros_2=environment["ROS_VERSION"] == "2")
    contaminated = [name for name, item in report["modules"].items()
                    if item.get("file") and any(token in item["file"]
                    for token in ("/.venv", "/venv/", "/conda/", "/miniconda", "/anaconda"))]
    contract["no_loaded_virtualenv_modules"] = not contaminated
    report["runtime_contract"] = contract
    report["loaded_virtualenv_modules"] = contaminated
    if any(environment[key] for key in ("VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONHOME")):
        report["warnings"].append("Python environment variables are set; inspect actual interpreter and module paths")
    if any(token in (environment["PYTHONPATH"] or "") for token in ("venv", "conda")):
        report["warnings"].append("PYTHONPATH contains a virtual-environment path; it was not removed")
    if site.ENABLE_USER_SITE:
        report["warnings"].append("User site packages are enabled; PYTHONNOUSERSITE was not changed")
    names = ("robot1 pbl_interfaces pbl_perception pbl_handoff pbl_replay yolo_ros "
             "yolo_msgs yolo_onnxruntime_vendor "
             "rosbag2_storage_default_plugins").split()
    if avsim:
        names += "team_07 av_sim_bringup ros_tcp_endpoint".split()
    for name in names:
        try:
            from ament_index_python.packages import get_package_prefix
            prefix = get_package_prefix(name)
            expected_install = None
            if name.startswith("yolo_"):
                expected_install = Path(yolo_install)
            elif name in ("team_07", "av_sim_bringup", "ros_tcp_endpoint"):
                expected_install = Path(avsim) / "ros2_ws/install"
            expected = expected_install is None or Path(prefix).is_relative_to(expected_install)
            version = ET.parse(Path(prefix) / "share" / name / "package.xml").findtext("version")
            source_manifest = Path(project) / "src" / name / "package.xml"
            expected_version = None
            if name in ("robot1", "pbl_interfaces", "pbl_perception", "pbl_handoff", "pbl_replay"):
                expected_version = ET.parse(source_manifest).findtext("version")
                expected = (Path(prefix).is_relative_to(Path(project) / "output/colcon/install")
                            and version == expected_version)
            report["packages"][name] = dict(ok=expected, prefix=prefix, version=version,
                expected_source_version=expected_version,
                expected_install=str(expected_install) if expected_install else None)
        except Exception as error:
            report["packages"][name] = dict(ok=False, error=f"{type(error).__name__}: {error}")
    own = {"robot1", "pbl_interfaces", "pbl_perception", "pbl_handoff"}
    for name, item in report["modules"].items():
        package = name.split(".", 1)[0]
        if package in own:
            prefix = report["packages"].get(package, {}).get("prefix")
            matches = module_from_prefix(item.get("file"), prefix)
            item.update(ok=item["ok"] and matches, expected_prefix=prefix,
                        module_in_selected_prefix=matches)
    optional = report["optional_physical_camera"] = dict(required=False, hardware="NOT_TESTED")
    try:
        sdk = importlib.util.find_spec("pyrealsense2")
        optional["pyrealsense2"] = dict(status="PASS" if sdk else "NOT_READY",
                                       file=sdk.origin if sdk else None, method="module_spec_only")
    except (ImportError, ValueError) as error:
        optional["pyrealsense2"] = dict(status="NOT_READY", error=str(error))
    try:
        prefix = get_package_prefix("realsense2_camera")
        optional["realsense2_camera"] = dict(status="PASS", prefix=prefix,
            version=ET.parse(Path(prefix) / "share/realsense2_camera/package.xml").findtext("version"))
    except Exception as error:
        optional["realsense2_camera"] = dict(status="NOT_READY", error=str(error))
    try:
        import rosbag2_py
        readers = sorted(rosbag2_py.get_registered_readers())
        writers = sorted(rosbag2_py.get_registered_writers())
        report["functions"]["sqlite3_storage"] = dict(ok="sqlite3" in readers and "sqlite3" in writers,
            readers=readers, writers=writers)
    except Exception as error:
        report["functions"]["sqlite3_storage"] = dict(ok=False, error=f"{type(error).__name__}: {error}")
    try:
        from rclpy.serialization import serialize_message, deserialize_message
        from sensor_msgs.msg import Image
        from pbl_interfaces.msg import ObjectEstimate, ObjectEstimateArray
        from pbl_interfaces.action import PickToInspection
        types = (Image, ObjectEstimate, ObjectEstimateArray, PickToInspection.Goal)
        required_fields = {"dimensions_source", "observed_to_fit_area", "outline_resolution_m", "yaw_period_rad"}
        if not required_fields.issubset(ObjectEstimate.get_fields_and_field_types()):
            raise RuntimeError("pbl_interfaces is stale; source/build/source the current B/C/H contract")
        for kind in types:
            value = kind()
            restored = deserialize_message(serialize_message(value), kind)
            if restored != value:
                raise RuntimeError(f"CDR roundtrip differs for {kind.__name__}")
        report["functions"]["generated_cdr"] = dict(ok=True, messages=[kind.__name__ for kind in types])
    except Exception as error:
        report["functions"]["generated_cdr"] = dict(ok=False, error=f"{type(error).__name__}: {error}")
    try:
        import numpy as np
        from cv_bridge import CvBridge
        image = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
        bridge = CvBridge()
        restored = bridge.imgmsg_to_cv2(bridge.cv2_to_imgmsg(image, encoding="bgr8"), "bgr8")
        if not np.array_equal(image, restored):
            raise RuntimeError("CvBridge roundtrip differs")
        report["functions"]["cv_bridge_numpy"] = dict(ok=True, shape=list(image.shape))
    except Exception as error:
        report["functions"]["cv_bridge_numpy"] = dict(ok=False, error=f"{type(error).__name__}: {error}")
    for name in ("rclpy._rclpy_pybind11", "cv_bridge.boost.cv_bridge_boost"):
        try:
            module = importlib.import_module(name)
            report["native_libraries"][name] = dict(path=module.__file__)
        except Exception as error:
            report["native_libraries"][name] = dict(ok=False, error=str(error))
    replay = report["packages"].get("pbl_replay", {}).get("prefix")
    if replay:
        report["native_libraries"]["check_replay"] = dict(path=str(Path(replay) / "lib/pbl_replay/check_replay"))
    vendor = report["packages"].get("yolo_onnxruntime_vendor", {}).get("prefix")
    if vendor:
        report["optional_native_libraries"]["cuda_provider"] = dict(
            path=str(Path(vendor) / "lib/libonnxruntime_providers_cuda.so"),
            inference="NOT_TESTED", required=False)
    for item in (*report["native_libraries"].values(), *report["optional_native_libraries"].values()):
        if "path" not in item:
            continue
        try:
            check = subprocess.run(["ldd", item["path"]], capture_output=True, text=True, timeout=8)
            item.update(ok=check.returncode == 0 and "not found" not in check.stdout,
                        missing=[line.strip() for line in check.stdout.splitlines() if "not found" in line],
                        resolved_libraries=sum(" => /" in line for line in check.stdout.splitlines()))
            if check.returncode:
                item["error"] = check.stderr.strip() or check.stdout.strip()
        except (OSError, subprocess.TimeoutExpired) as error:
            item.update(ok=False, error=f"{type(error).__name__}: {error}")
checks = [item["ok"] for group in ("modules", "packages", "functions", "native_libraries")
          for item in report[group].values()]
checks += list(report.get("runtime_contract", {}).values())
report["status"] = "PASS" if checks and all(checks) else "NOT_READY"
print("---\n" + yaml.safe_dump(report, sort_keys=False))
'''


def inspect(python, mode, avsim_root, yolo_install, timeout):
    import inspect as source_inspect
    flags = ["-I"] if mode == "mujoco" else []
    environment = None
    if mode == "learning":
        # Match train.sh's child environment, including current user-site wheels.
        environment = os.environ.copy()
        for key in ("PYTHONHOME", "PYTHONPATH", "PYTHONNOUSERSITE"):
            environment.pop(key, None)
    # One implementation is used by both the probe and direct operational checks.
    source = "from pathlib import Path\n" + source_inspect.getsource(module_from_prefix) + "\n" + PROBE
    command = [str(python), *flags, "-B", "-c", source, mode,
               str(avsim_root) if avsim_root else "", str(PROJECT), str(yolo_install)]
    try:
        process = subprocess.run(command, capture_output=True, text=True, timeout=timeout, env=environment)
        result = yaml.safe_load(process.stdout.rsplit("---\n", 1)[-1])
        if process.returncode or not isinstance(result, dict):
            return dict(status="NOT_READY", error=process.stderr.strip() or "probe returned no YAML mapping",
                        exit_code=process.returncode, interpreter_requested=str(python))
        if process.stderr.strip():
            result["stderr"] = process.stderr.strip()
        result["isolated_python_flags"] = flags
        return result
    except subprocess.TimeoutExpired:
        return dict(status="NOT_READY", error="interpreter probe timed out", timeout_seconds=timeout,
                    interpreter_requested=str(python))
    except (OSError, yaml.YAMLError) as error:
        return dict(status="NOT_READY", error=f"{type(error).__name__}: {error}",
                    interpreter_requested=str(python))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("ros", "all"), default="ros",
                        help="all also inspects optional learning/MuJoCo; --require-* makes them required")
    parser.add_argument("--avsim-root", type=Path, help="optional: also inspect the separate AVSim workspace")
    parser.add_argument("--yolo-install", type=Path,
                        help="YOLO underlay install (default: sibling realsense_ws/install)")
    parser.add_argument("--ros-python", default="/usr/bin/python3")
    parser.add_argument("--learn-python", type=Path, help="default: /usr/bin/python3, with the same user-site policy as train.sh")
    parser.add_argument("--mujoco-python", type=Path, default=PROJECT / ".venv-mujoco/bin/python")
    parser.add_argument("--require-learning", action="store_true", help="require learning imports/metadata with train.sh user-site policy")
    parser.add_argument("--require-mujoco", action="store_true", help="require isolated MuJoCo imports")
    parser.add_argument("--timeout", type=float, default=45, help="maximum seconds per interpreter probe")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not 0 < args.timeout <= 60:
        parser.error("--timeout must be greater than 0 and at most 60 seconds")
    avsim = args.avsim_root.absolute() if args.avsim_root else None
    yolo_install = (args.yolo_install or
                    (avsim / "ros2_ws/install" if avsim else PROJECT.parent / "realsense_ws/install")).absolute()
    report = dict(scope=args.scope, project_root=str(PROJECT), avsim_root=str(avsim) if avsim else None,
                  yolo_install=str(yolo_install),
                  diagnostic_interpreter=sys.executable, status_meaning="required software checks only",
                  ros=inspect(args.ros_python, "ros", avsim, yolo_install, args.timeout),
                  not_tested=["DDS between processes/PCs", "Unity simulation or driving",
                              "physical camera/robot", "training", "CPU/CUDA/TensorRT model inference"])
    required = {"ros": report["ros"]["status"]}
    for mode, selected, needed in (("learning", args.learn_python or Path("/usr/bin/python3"), args.require_learning),
                                    ("mujoco", args.mujoco_python, args.require_mujoco)):
        if args.scope == "all" or needed:
            report[mode] = inspect(selected.absolute(), mode, avsim, yolo_install, args.timeout)
            if needed:
                required[mode] = report[mode]["status"]
        else:
            report[mode] = dict(status="NOT_TESTED", reason="use --scope all or --require-" + mode)
    report["required_status"] = required
    report["status"] = "PASS" if all(value == "PASS" for value in required.values()) else "NOT_READY"
    if args.out:
        try:
            if args.out.suffix.lower() not in (".yaml", ".yml"):
                raise ValueError("dependency report output must use .yaml or .yml")
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(yaml.safe_dump(report, allow_unicode=True, sort_keys=False))
        except (OSError, ValueError) as error:
            report.update(status="NOT_READY", output_error=f"{type(error).__name__}: {error}")
    print(yaml.safe_dump(report, allow_unicode=True, sort_keys=False), end="")
    return int(report["status"] != "PASS")


if __name__ == "__main__":
    sys.exit(main())
